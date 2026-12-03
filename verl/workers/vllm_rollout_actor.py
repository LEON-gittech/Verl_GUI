# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Ray Actor wrapper for vLLMRollout for merged checkpoint architecture.
Provides direct vLLM rollout workers without FSDP overhead.
"""

import logging
import os
import ray
import torch
import torch.distributed as dist
from typing import Optional
from torch.distributed.device_mesh import init_device_mesh

from ..protocol import DataProto
from ..single_controller.base import Worker
from ..single_controller.base.decorator import Dispatch, register
from ..utils.tokenizer import get_tokenizer
from .rollout.vllm_rollout_spmd import vLLMRollout
from .rollout.config import RolloutConfig
from .rollout.base import BaseRollout
from transformers import AutoConfig, GenerationConfig


@ray.remote
class vLLMRolloutActor(Worker):
    """
    Ray Actor wrapper for vLLMRollout for merged checkpoint architecture.
    
    Inherits from Worker to get proper environment variable setup (LOCAL_RANK, etc.)
    that vLLM requires. Provides direct vLLM inference workers that can load merged 
    checkpoints without requiring FSDP operations or complex weight synchronization.
    """
    
    def __init__(self, model_path: str, config: RolloutConfig, tokenizer_path: Optional[str] = None, trust_remote_code: bool = True):
        """Initialize vLLM rollout actor

        Args:
            model_path: Path to the model
            config: Rollout configuration
            tokenizer_path: Path to tokenizer (defaults to model_path)
            trust_remote_code: Whether to trust remote code
        """
        # Configure logging for Ray worker process
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
            force=True
        )

        # Initialize Worker first to set up environment variables (LOCAL_RANK, etc.)
        super().__init__()
        
        # Initialize distributed if not already initialized
        if not dist.is_initialized():
            # Use the latest version of distributed initialization
            # This avoids device mapping issues in Ray placement groups
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            device_name = "cuda"  # Assume CUDA since we're on GPU cluster
            nccl_backend = "nccl"
            dist.init_process_group(
                backend=f"cpu:gloo,{device_name}:{nccl_backend}",
                rank=rank,
                world_size=world_size,
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )
        
        # Initialize device mesh for tensor parallelism
        tp_size = config.tensor_parallel_size
        dp_size = self.world_size // tp_size
        assert self.world_size % tp_size == 0, (
            f"rollout world size: {self.world_size} is not divisible by tp size: {tp_size}"
        )
        self.rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))
        
        # # Improve numerical stability (matching FSDPWorker)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        
        self.model_path = model_path
        self.config = config
        self.tokenizer_path = tokenizer_path or model_path
        self.trust_remote_code = trust_remote_code
        
        # Initialize tokenizer
        self.tokenizer = get_tokenizer(
            self.tokenizer_path,
            trust_remote_code=self.trust_remote_code,
            use_fast=True,
        )
        
        # Load model config (needed for generation config fallback)
        self.model_config = AutoConfig.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        
        # Load generation config with fallback
        try:
            self.generation_config = GenerationConfig.from_pretrained(self.model_path)
        except Exception:
            self.generation_config = GenerationConfig.from_model_config(self.model_config)
        
        # Initialize vLLM rollout worker
        # Note: We use the original vLLMRollout but will override its vLLM engine creation
        self.rollout_worker = self._create_standalone_vllm_rollout(
            model_path=self.model_path,
            config=self.config, 
            tokenizer=self.tokenizer
        )
        
        logging.info(f"vLLMRolloutActor initialized with model: {model_path}")
    
    def _create_standalone_vllm_rollout(self, model_path: str, config: RolloutConfig, tokenizer):
        """Create standalone vLLM rollout for Ray actor
        
        Creates a simplified vLLM rollout that doesn't use FSDP-specific distributed settings.
        """
        return StandaloneVLLMRollout(model_path, config, tokenizer, generation_config=self.generation_config)
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, checkpoint_path: str):
        """Load merged checkpoint weights into vLLM engine
        
        Args:
            checkpoint_path: Path to merged checkpoint directory containing model.pt
        """
        return self.rollout_worker.load_checkpoint(checkpoint_path)
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Generate sequences using vLLM
        
        Args:
            prompts: Input prompts as DataProto
            
        Returns:
            DataProto: Generated sequences and metadata
        """
        # Add required meta_info for vLLM (matching FSDP behavior)
        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id
            if self.generation_config is not None
            else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id
            if self.generation_config is not None
            else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        
        # Preprocess Position IDs for vLLM compatibility (matching FSDP behavior)
        try:
            # 预处理Position IDs以确保与vLLM兼容
            if hasattr(prompts, 'batch') and isinstance(prompts.batch, dict) and 'position_ids' in prompts.batch:
                position_ids = prompts.batch['position_ids']
                if position_ids is not None:
                    from ..utils.position_ids_manager import get_position_ids_manager
                    manager = get_position_ids_manager(debug=False)
                    
                    # 对于rollout（vLLM），使用2D兼容格式
                    if manager.detect_qwen2vl_3d_position_ids(position_ids):
                        prompts.batch['position_ids'] = manager.normalize_position_ids_format(
                            position_ids, target_format="2d_compatible"
                        )
        except ImportError:
            # 回退到基本的连续性保证
            if hasattr(prompts, 'batch') and isinstance(prompts.batch, dict) and 'position_ids' in prompts.batch:
                position_ids = prompts.batch['position_ids']
                if position_ids is not None:
                    prompts.batch['position_ids'] = position_ids.contiguous()
        
        return self.rollout_worker.generate_sequences(prompts)
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_generate_sequences(self):
        """Prepare for sequence generation (no-op for vLLM-only workers)"""
        # vLLM workers don't need special preparation like FSDP workers
        pass
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_generate_sequences(self):
        """Finish sequence generation (no-op for vLLM-only workers)"""
        # vLLM workers don't need special cleanup like FSDP workers
        pass
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_worker_info(self):
        """Get worker information for debugging"""
        return {
            'worker_type': 'vLLMRolloutActor',
            'model_path': self.model_path,
            'architecture_mode': 'merged_checkpoint',
            'has_vllm_engine': hasattr(self.rollout_worker, 'inference_engine'),
        }


class StandaloneVLLMRollout(vLLMRollout):
    """Standalone vLLM rollout for Ray actors
    
    Similar to vLLMRollout but removes FSDP-specific distributed settings
    that cause conflicts in independent Ray actors.
    """
    
    def __init__(self, model_path: str, config: RolloutConfig, tokenizer, generation_config=None):
        """Initialize standalone vLLM rollout

        Args:
            model_path: Path to the model
            config: Rollout configuration
            tokenizer: Tokenizer instance
            generation_config: Generation config for token IDs
        """
        # Configure logging for Ray worker process
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
            force=True
        )

        # Store generation_config before calling parent init
        self.generation_config = generation_config

        # Don't call parent __init__ - we'll override the vLLM creation
        BaseRollout.__init__(self)
        
        import os
        import torch
        from vllm import LLM, SamplingParams
        from verl.utils.torch_dtypes import PrecisionType
        
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

        # Choose initialization path based on config
        if config.use_enhanced_vllm_init:
            if self.rank == 0:
                logging.info(f"StandaloneVLLMRollout: Using ENHANCED vLLM initialization")
            # When max_steps > 15, don't restrict max_model_len so vLLM uses
            # the model's native maximum (e.g., 32768 for UI-TARS-1.5-7B).
            # Longer rollouts produce longer conversations that need more context.
            if getattr(config, 'max_steps', 15) > 15:
                if self.rank == 0:
                    logging.info(f"StandaloneVLLMRollout: max_steps={config.max_steps} > 15, "
                                 f"unsetting max_model_len (was {config.max_model_len}) to use model's native max")
                config.max_model_len = None
            # Call parent class's enhanced initialization
            self._init_vllm_enhanced(model_path, config, tokenizer)
        else:
            if self.rank == 0:
                logging.info(f"StandaloneVLLMRollout: Using LEGACY vLLM initialization")

            # Legacy inline initialization (original code)
            # Check batch configuration
            if config.max_num_batched_tokens < config.prompt_length + config.response_length:
                raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")

            # Prepare vLLM initialization kwargs
            vllm_init_kwargs = {}
            if config.limit_images > 0:
                vllm_init_kwargs = {"limit_mm_per_prompt": {"image": config.limit_images}}

            # Create standalone vLLM engine with proper distributed settings
            vllm_seed = getattr(config, 'seed', 42)

            self.inference_engine = LLM(
                model=model_path,
                skip_tokenizer_init=False,
                tensor_parallel_size=config.tensor_parallel_size,
                dtype=PrecisionType.to_str(PrecisionType.to_dtype(config.dtype)),
                gpu_memory_utilization=config.gpu_memory_utilization,
                enforce_eager=config.enforce_eager,
                enable_sleep_mode=config.free_cache_engine,
                disable_mm_preprocessor_cache=True,
                disable_log_stats=config.disable_log_stats,
                enable_chunked_prefill=config.enable_chunked_prefill,
                distributed_executor_backend="external_launcher",
                disable_custom_all_reduce=True,
                seed=vllm_seed,
                **vllm_init_kwargs
            )

            # Set up sampling params
            sampling_kwargs = {"max_tokens": config.response_length, "detokenize": False}
            default_sampling_params = SamplingParams()
            for key in config.to_dict().keys():
                if hasattr(default_sampling_params, key):
                    sampling_kwargs[key] = getattr(config, key)

            self.sampling_params = SamplingParams(**sampling_kwargs)
            self.sampling_params.n = 1

        # Log padding mode (common to both paths)
        padding_mode = "dynamic" if config.enable_dynamic_padding else "fixed"
        logging.info(f"[rank={self.rank}] Response padding mode: {padding_mode}")
        if config.enable_dynamic_padding:
            logging.info(f"[rank={self.rank}] Note: Using dynamic padding - significantly reduces token waste")

        logging.info(f"[rank={self.rank}] Standalone vLLM engine created successfully for Ray actor")

