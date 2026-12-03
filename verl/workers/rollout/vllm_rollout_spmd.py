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
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
"""

import os
import logging
import inspect
from contextlib import contextmanager
from typing import Any, Dict, List, Union, Optional
from pathlib import Path

import numpy as np
import torch
import torch.distributed
from tensordict import TensorDict
from transformers import PreTrainedTokenizer, AutoConfig
from vllm import LLM, RequestOutput, SamplingParams

from ...protocol import DataProto
from ...utils import torch_functional as VF
from ...utils.torch_dtypes import PrecisionType
from .base import BaseRollout
from .config import RolloutConfig


def _repeat_interleave(value: Union[torch.Tensor, np.ndarray], repeats: int) -> Union[torch.Tensor, List[Any]]:
    if isinstance(value, torch.Tensor):
        return value.repeat_interleave(repeats, dim=0)
    else:
        return np.repeat(value, repeats, axis=0)


class vLLMRollout(BaseRollout):
    def __init__(self, model_path: str, config: RolloutConfig, tokenizer: PreTrainedTokenizer):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            model_path: Path to the model
            config: Rollout configuration
            tokenizer: The task/model tokenizer
        """
        # Configure logging for Ray worker process
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
            force=True
        )

        super().__init__()
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

        # Choose initialization path based on config
        if config.use_enhanced_vllm_init:
            if self.rank == 0:
                logging.info(f"Using ENHANCED vLLM initialization (verl pattern)")
            self._init_vllm_enhanced(model_path, config, tokenizer)
        else:
            if self.rank == 0:
                logging.info(f"Using LEGACY vLLM initialization (Verl-GUI pattern)")
            self._init_vllm_legacy(model_path, config)

        # Log padding mode (common to both)
        padding_mode = "dynamic" if config.enable_dynamic_padding else "fixed"
        if self.rank == 0:
            print(f"Response padding mode: {padding_mode}")
            if config.enable_dynamic_padding:
                print(f"Note: Using dynamic padding - significantly reduces token waste compared to fixed padding")

    def _init_vllm_legacy(self, model_path: str, config: RolloutConfig):
        """Legacy Verl-GUI initialization logic - keep as-is for compatibility"""
        if torch.distributed.is_initialized() and config.tensor_parallel_size > torch.distributed.get_world_size():
            raise ValueError("Tensor parallelism size should be less than world size.")

        if self.rank == 0:
            print(f"max_num_batched_tokens: {config.max_num_batched_tokens}, prompt_length: {config.prompt_length}, response_length: {config.response_length}")
        if config.max_num_batched_tokens < config.prompt_length + config.response_length:
            raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")

        vllm_init_kwargs = {}
        if config.limit_images > 0:
            vllm_init_kwargs = {"limit_mm_per_prompt": {"image": config.limit_images, "video": 0}}

        self.inference_engine = LLM(
            model=model_path,
            skip_tokenizer_init=False,
            tensor_parallel_size=config.tensor_parallel_size,
            dtype=PrecisionType.to_str(PrecisionType.to_dtype(config.dtype)),
            gpu_memory_utilization=config.gpu_memory_utilization,
            enforce_eager=config.enforce_eager,
            enable_sleep_mode=True,
            distributed_executor_backend="external_launcher",
            disable_custom_all_reduce=True,
            disable_mm_preprocessor_cache=True,
            disable_log_stats=config.disable_log_stats,
            enable_chunked_prefill=config.enable_chunked_prefill,
            **vllm_init_kwargs,
        )

        # Offload vllm model to reduce peak memory usage
        self.inference_engine.sleep(level=1)
        self.sleep_level = 1  # Fixed sleep level for legacy mode

        # Sampling params - old pattern
        sampling_kwargs = {"max_tokens": config.response_length, "detokenize": False}
        default_sampling_params = SamplingParams()
        for key in config.to_dict().keys():
            if hasattr(default_sampling_params, key):
                sampling_kwargs[key] = getattr(config, key)

        if self.rank == 0:
            print(f"Sampling params: {sampling_kwargs}.")
        self.sampling_params = SamplingParams(**sampling_kwargs)
        self.sampling_params.n = 1

    def _init_vllm_enhanced(self, model_path: str, config: RolloutConfig, tokenizer: PreTrainedTokenizer):
        """New verl-based enhanced initialization logic with comprehensive validation"""
        # Sleep level configuration
        if config.layered_summon:
            self.sleep_level = 1
        else:
            try:
                from verl.third_party.vllm import VLLM_SLEEP_LEVEL
                self.sleep_level = VLLM_SLEEP_LEVEL
            except ImportError:
                logging.warning("Could not import VLLM_SLEEP_LEVEL, using default level=1")
                self.sleep_level = 1

        # Load model config for validation
        model_hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        trust_remote_code = True

        # Tensor parallel validation
        tensor_parallel_size = config.tensor_parallel_size
        if torch.distributed.is_initialized():
            assert tensor_parallel_size <= torch.distributed.get_world_size(), (
                f"tensor parallel size ({tensor_parallel_size}) should be <= world size ({torch.distributed.get_world_size()})"
            )

        # Context length validation with RoPE scaling support
        rope_scaling_config = getattr(model_hf_config, "rope_scaling", None)
        if not rope_scaling_config:
            # Try multiple locations for max_position_embeddings
            max_position_embeddings = None
            if hasattr(model_hf_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.max_position_embeddings
            elif hasattr(model_hf_config, "llm_config") and hasattr(model_hf_config.llm_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.llm_config.max_position_embeddings
            elif hasattr(model_hf_config, "text_config") and hasattr(model_hf_config.text_config, "max_position_embeddings"):
                max_position_embeddings = model_hf_config.text_config.max_position_embeddings

            if max_position_embeddings is None:
                raise ValueError("max_position_embeddings not found in model config")

            if self.rank == 0:
                print(f"Model max_position_embeddings: {max_position_embeddings}")

            assert max_position_embeddings >= config.prompt_length + config.response_length, (
                f"model context length ({max_position_embeddings}) should be >= "
                f"total sequence length ({config.prompt_length + config.response_length})"
            )
        else:
            # RoPE scaling case
            rope_scaling_factor = rope_scaling_config.get("factor", 1.0)
            effective_context = int(model_hf_config.max_position_embeddings * rope_scaling_factor)

            if self.rank == 0:
                print(f"Model max_position_embeddings: {model_hf_config.max_position_embeddings}")
                print(f"RoPE scaling factor: {rope_scaling_factor}")
                print(f"Effective context length: {effective_context}")

            assert effective_context >= config.prompt_length + config.response_length, (
                f"effective context length ({effective_context}) with RoPE scaling factor {rope_scaling_factor} "
                f"should be >= total sequence length ({config.prompt_length + config.response_length})"
            )

        # max_model_len computation
        # None means let vLLM use the model's native max (e.g., 32768 for UI-TARS)
        if config.max_model_len is not None:
            max_model_len = config.max_model_len or (config.prompt_length + config.response_length)
            max_model_len = int(max_model_len)
        else:
            max_model_len = None
            if self.rank == 0:
                logging.info("max_model_len is None, vLLM will use model's native max_position_embeddings")

        # max_num_batched_tokens (only used when max_steps <= 15)
        max_num_batched_tokens = config.max_num_batched_tokens

        # Chunked prefill validation (skip when max_steps > 15 since we won't pass these params)
        if config.max_steps <= 15 and max_model_len is not None and max_num_batched_tokens < max_model_len and config.enable_chunked_prefill:
            raise ValueError(
                f"With chunked prefill enabled, max_num_batched_tokens ({max_num_batched_tokens}) "
                f"must be >= max_model_len ({max_model_len}). "
                f"Please increase max_num_batched_tokens or disable chunked prefill."
            )

        # load_format processing
        load_format = "dummy" if config.load_format.startswith("dummy") else config.load_format

        # engine_kwargs processing with None filtering
        engine_kwargs = config.engine_kwargs.copy() if config.engine_kwargs else {}
        engine_kwargs = {key: val for key, val in engine_kwargs.items() if val is not None}

        # VLM-specific settings
        if config.limit_images > 0:
            engine_kwargs["limit_mm_per_prompt"] = {"image": config.limit_images, "video": 0}
            # Disable MM preprocessor cache for VLM models during training
            engine_kwargs["disable_mm_preprocessor_cache"] = True

        # CUDAGraph compilation config
        compilation_config = None
        if not config.enforce_eager and config.cudagraph_capture_sizes:
            try:
                from omegaconf import ListConfig
                from vllm.config import CompilationConfig, CompilationLevel

                if isinstance(config.cudagraph_capture_sizes, (list, ListConfig)):
                    # Convert to list to ensure compatibility
                    capture_sizes = list(config.cudagraph_capture_sizes)
                    compilation_config = CompilationConfig(
                        level=CompilationLevel.PIECEWISE,
                        cudagraph_capture_sizes=capture_sizes
                    )
                    if self.rank == 0:
                        logging.info(f"CUDAGraph enabled with custom capture sizes: {capture_sizes}")
                else:
                    if self.rank == 0:
                        logging.warning(f"cudagraph_capture_sizes must be a list, got {type(config.cudagraph_capture_sizes)}")
            except ImportError as e:
                if self.rank == 0:
                    logging.warning(f"Could not import CUDAGraph config: {e}")

        # Prepare dtype conversion
        from verl.utils.torch_dtypes import PrecisionType
        converted_dtype = PrecisionType.to_str(PrecisionType.to_dtype(config.dtype))

        # Enhanced vLLM initialization
        llm_kwargs = dict(
            model=model_path,
            enable_sleep_mode=True,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=converted_dtype,  # Convert bf16 -> bfloat16
            enforce_eager=config.enforce_eager,
            gpu_memory_utilization=config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            skip_tokenizer_init=False,
            load_format=load_format,
            disable_log_stats=config.disable_log_stats,
            enable_chunked_prefill=config.enable_chunked_prefill,
            enable_prefix_caching=config.enable_prefix_caching,
            trust_remote_code=trust_remote_code,
            seed=config.seed,
            compilation_config=compilation_config,
            **engine_kwargs,
        )
        # Always pass max_num_seqs to vLLM - it controls concurrent sequence count,
        # not sequence length, and omitting it causes vLLM to default to 256 which
        # triggers CUDA graph compilation for ~35 batch sizes (minutes of silent hang).
        llm_kwargs["max_num_seqs"] = config.max_num_seqs
        # For longer rollouts (max_steps > 15), skip max_num_batched_tokens
        # to let vLLM use hardware-aware defaults and avoid OOM issues
        if config.max_steps > 15:
            if self.rank == 0:
                logging.info(
                    f"max_steps={config.max_steps} > 15, skipping max_num_batched_tokens "
                    f"to let vLLM use hardware-aware defaults (max_num_seqs={config.max_num_seqs})"
                )
        else:
            llm_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        # Only pass max_model_len if explicitly set; None lets vLLM use model's native max
        if max_model_len is not None:
            llm_kwargs["max_model_len"] = max_model_len

        self.inference_engine = LLM(**llm_kwargs)

        # NOTE: Don't sleep immediately in enhanced mode
        # Use layered_summon pattern instead

        # Enhanced sampling params
        kwargs = dict(
            n=1,
            logprobs=0,  # Can be recomputed by actor
            max_tokens=config.response_length,
            repetition_penalty=config.repetition_penalty,
        )

        kwargs["detokenize"] = False

        # Add any sampling params from config
        for k in config.to_dict().keys():
            if hasattr(SamplingParams(), str(k)) and k != "seed":  # seed is for LLM, not sampling
                kwargs[k] = getattr(config, k)

        kwargs["n"] = 1  # Force n=1

        self.sampling_params = SamplingParams(**kwargs)

    def _get_model_for_weight_loading(self):
        """Get model from vLLM engine for weight loading.

        Always uses V0 engine path regardless of initialization mode.
        Both legacy and enhanced modes use distributed_executor_backend="external_launcher"
        which creates the driver_worker -> worker hierarchy.

        Returns:
            vLLM model instance for weight loading
        """
        return (self.inference_engine.llm_engine
                .model_executor.driver_worker.worker
                .model_runner.model)

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)

        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        # left-padded attention_mask
        input_ids: torch.Tensor = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask: torch.Tensor = prompts.batch["attention_mask"]
        position_ids: torch.Tensor = prompts.batch["position_ids"]
        eos_token_id: int = prompts.meta_info["eos_token_id"]
        if self.rank == 0:
            print(f"eos_token_id {eos_token_id}")
        batch_size = input_ids.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        if batch_size != len(non_tensor_batch["raw_prompt_ids"]):
            raise RuntimeError("vllm sharding manager is not work properly.")

        if "multi_modal_data" in non_tensor_batch:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(
                non_tensor_batch.pop("raw_prompt_ids"), non_tensor_batch.pop("multi_modal_data")
            ):
                vllm_inputs.append({"prompt_token_ids": list(raw_prompt_ids), "multi_modal_data": multi_modal_data})
        else:
            vllm_inputs = [
                {"prompt_token_ids": list(raw_prompt_ids)} for raw_prompt_ids in non_tensor_batch.pop("raw_prompt_ids")
            ]

        # users can customize different sampling_params at different run
        with self.update_sampling_params(**prompts.meta_info):
            completions: List[RequestOutput] = self.inference_engine.generate(
                prompts=vllm_inputs, sampling_params=self.sampling_params, use_tqdm=(self.rank == 0)
            )

            # response_ids = [output.token_ids for completion in completions for output in completion.outputs]
            # assistant_prefix = "<|im_start|>assistant\n"
            # prefix_tokens = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)
            # print(f"assistant_prefix: {prefix_tokens}")
            # print(f"response_ids: {response_ids[0][:100]}")



            # Get raw response token IDs from vLLM (returns tuples of token IDs)
            raw_response_ids = [output.token_ids for completion in completions for output in completion.outputs]

            # For stepwise mode, normalize EOS/newline only (no assistant prefix injection)
            if prompts.meta_info.get("enable_stepwise", False):
                if self.rank == 0:
                    print("Stepwise mode: normalizing EOS/newline; no assistant prefix injection")

                # Tokenize suffix components separately to handle partial cases
                eos_token = "<|im_end|>"
                newline_token = "\n"
                eos_token_ids = self.tokenizer.encode(eos_token, add_special_tokens=False)
                newline_token_ids = self.tokenizer.encode(newline_token, add_special_tokens=False)
                full_suffix_tokens = eos_token_ids + newline_token_ids

                # Process each response
                response_ids = []  # Normalized responses (training/env)

                for raw_tokens in raw_response_ids:
                    # Convert tuple to list
                    tokens_list = list(raw_tokens)

                    # Check what suffix components are missing
                    has_eos = False
                    has_newline = False

                    # Check if ends with full suffix
                    if len(tokens_list) >= len(full_suffix_tokens):
                        if tokens_list[-len(full_suffix_tokens):] == full_suffix_tokens:
                            has_eos = True
                            has_newline = True

                    # If not full suffix, check for just EOS token
                    if not (has_eos and has_newline):
                        if len(tokens_list) >= len(eos_token_ids):
                            if tokens_list[-len(eos_token_ids):] == eos_token_ids:
                                has_eos = True

                    # Build the suffix tokens to add
                    tokens_to_add = []
                    if not has_eos:
                        tokens_to_add.extend(eos_token_ids)
                    if not has_newline:
                        tokens_to_add.extend(newline_token_ids)

                    # Create normalized response (append missing EOS/newline only)
                    tokens_norm = tokens_list + tokens_to_add
                    response_ids.append(tokens_norm)

            else:
                # Non-stepwise mode: just convert tuples to lists
                response_ids = [list(tokens) for tokens in raw_response_ids]

            # Rank0-only: Log decoded model responses before padding (simplified)
            if self.rank == 0 and response_ids:
                print(f"[Generation] samples={len(response_ids)}")
                for idx, token_ids in enumerate(response_ids[:3]):
                    try:
                        decoded_text = self.tokenizer.decode(token_ids, skip_special_tokens=False)
                        print(f"[Sample {idx}] tokens={len(token_ids)}, response:\n{decoded_text}")
                    except Exception as e:
                        print(f"[Sample {idx}] Failed to decode: {e}")

            # Conditional padding based on configuration
            # NOTE: Response padding here is TEMPORARY right padding for batch processing.
            # This padding will be stripped when caching step records in _cache_step_record_slices.
            # Each step's input comes fresh from env_worker's history_messages, NOT from cached records.
            if self.config.enable_dynamic_padding:
                # Dynamic padding: only pad within batch to max length
                response_ids = VF.dynamic_pad_sequences(
                    [torch.tensor(ids, dtype=torch.long, device=input_ids.device) for ids in response_ids],
                    pad_token_id=self.pad_token_id,
                    left_pad=False  # Response padding is right padding
                )
            else:
                # Fixed padding: pad each response to max_response_length
                response_ids = VF.pad_2d_list_to_length(
                    response_ids, self.pad_token_id, max_length=self.config.response_length
                ).to(input_ids.device)
                
                # Log response length statistics for debugging
                if self.rank == 0:
                    actual_lengths = [len(ids) for ids in response_ids]
                    max_len = max(actual_lengths) if actual_lengths else 0
                    avg_len = sum(actual_lengths) / len(actual_lengths) if actual_lengths else 0
                    # print(f"Dynamic padding - actual response lengths: {actual_lengths}")
                    # print(f"Dynamic padding - max: {max_len}, avg: {avg_len:.1f}, would have wasted: {batch_size * (self.config.response_length - max_len)} tokens")

            # Get the padded response tensor dimension (uniform for all samples)
            response_length = response_ids.size(1)

            if self.sampling_params.n > 1:
                batch_size = batch_size * self.sampling_params.n
                input_ids = _repeat_interleave(input_ids, self.sampling_params.n)
                attention_mask = _repeat_interleave(attention_mask, self.sampling_params.n)
                position_ids = _repeat_interleave(position_ids, self.sampling_params.n)
                if "multi_modal_inputs" in non_tensor_batch.keys():
                    non_tensor_batch["multi_modal_inputs"] = _repeat_interleave(
                        non_tensor_batch["multi_modal_inputs"], self.sampling_params.n
                    )

        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)

        # Fix: Compute position IDs correctly for padding tokens
        # Padding tokens should have position ID = 1, consistent with prompt padding behavior
        # Get actual response lengths from response_mask (before padding)
        # response_mask is 1 for actual tokens, 0 for padding
        # Note: We need to compute response_mask first to know actual lengths
        response_mask = VF.get_response_mask(
            response_ids=response_ids, eos_token_id=eos_token_id, dtype=attention_mask.dtype
        )

        actual_response_lengths = response_mask.sum(dim=-1)  # (batch_size,)

        # Initialize response position IDs with 1s (for padding positions)
        if position_ids.dim() == 3:  # qwen2vl mrope
            response_position_ids = torch.ones(
                batch_size, 3, response_length,
                dtype=position_ids.dtype, device=position_ids.device
            )
        else:
            response_position_ids = torch.ones(
                batch_size, response_length,
                dtype=position_ids.dtype, device=position_ids.device
            )

        # Compute incremental positions only for actual tokens (non-padding)
        for b in range(batch_size):
            actual_len = int(actual_response_lengths[b].item())
            if actual_len > 0:
                delta = torch.arange(1, actual_len + 1, device=position_ids.device)
                if position_ids.dim() == 3:  # qwen2vl mrope
                    last_pos = position_ids[b, :, -1]  # (3,)
                    # Expand last_pos and add delta for actual tokens only
                    response_position_ids[b, :, :actual_len] = last_pos.unsqueeze(-1) + delta.unsqueeze(0)
                else:
                    last_pos = position_ids[b, -1]  # scalar
                    response_position_ids[b, :actual_len] = last_pos + delta

        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1 | 1,1,1,0,0,0,0,0]
        # position_ids:   [1,1,1,1,0,1,2,3 | 4,5,6,1,1,1,1,1]  (padding gets 1)
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        # Note: response_mask was already computed above for position ID calculation
        attention_mask = torch.cat((attention_mask, response_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch_dict = {
            "prompts": input_ids,
            "responses": response_ids,
            "input_ids": sequence_ids,  # here input_ids become the whole sentences
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
        }

        # response_wo_prefix removed; normalized responses are in 'responses'

        batch = TensorDict(batch_dict, batch_size=batch_size)

        # Rank0-only debug: decode input_ids[0] after removing image/pad tokens
        # if self.rank == 0 and batch_size > 0:
        #     try:
        #         seq0 = sequence_ids[0].detach().cpu().tolist()
        #         pad_id = self.pad_token_id
        #         image_pad_id = 151655  # Qwen2VL image pad token id
        #
        #         # Filter out pad tokens (often used for <image_pad> as well)
        #         filtered_ids = [tid for tid in seq0 if tid not in (pad_id, image_pad_id)]
        #
        #         decoded = self.tokenizer.decode(filtered_ids, skip_special_tokens=False)
        #         print("[Rank0] Decoded input_ids sample0 (img_pad removed):")
        #         print(decoded)
        #         print(f"[Rank0] input_ids sample0 length after filter: {len(filtered_ids)}, last_ids: {filtered_ids[-10:] if len(filtered_ids) >= 10 else filtered_ids}")
        #     except Exception as e:
        #         logging.debug(f"Failed to decode input_ids sample0: {e}")

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint weights into vLLM engine with optimized GPU loading

        Following the pattern from fsdp_vllm.py for fast loading:
        1. Sleep vLLM to free GPU memory
        2. Load checkpoint directly to GPU (already in HuggingFace format)
        3. Wake up vLLM
        4. Load weights without tracking overhead (vLLM handles internal transformations)

        Note: No key transformation needed! FSDP checkpoints are already in HF format,
        and vLLM's load_weights() handles internal transformations (QKV fusion, TP sharding, etc.)

        Args:
            checkpoint_path: Path to the checkpoint (directory or .pt file)
        """
        try:
            import time
            start_time = time.time()
            logging.info(f"Loading checkpoint from: {checkpoint_path}")
            
            checkpoint_path = Path(checkpoint_path)
            
            # Step 1: Sleep vLLM to free GPU memory for checkpoint loading
            # This follows the pattern from fsdp_vllm.py
            logging.info("Sleeping vLLM engine to free GPU memory for checkpoint loading...")
            torch.cuda.empty_cache()  # Clear cache before sleep
            
            # Check if sleep method exists and supports level parameter
            if hasattr(self.inference_engine, 'sleep'):
                try:
                    # Try with level parameter first (newer vLLM versions)
                    self.inference_engine.sleep(level=1)  # level=1 offloads weights and KV cache
                except TypeError:
                    # Fallback to no parameter for older versions
                    self.inference_engine.sleep()
            
            torch.cuda.empty_cache()  # Clear cache after sleep to maximize available memory
            logging.info("vLLM engine sleeping, GPU memory freed")
            
            # Step 2: Load checkpoint directly to GPU (not CPU) for faster loading
            device = torch.cuda.current_device() if torch.cuda.is_available() else 'cpu'
            
            # Determine checkpoint format and load directly to GPU
            if checkpoint_path.is_dir():
                # HuggingFace format - load from directory
                logging.info("Loading HuggingFace format checkpoint directly to GPU...")
                state_dict = self._load_hf_checkpoint_to_gpu(checkpoint_path, device)
            elif checkpoint_path.suffix == '.pt':
                # Direct .pt file - load directly to GPU
                if not checkpoint_path.exists():
                    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
                logging.info("Loading .pt checkpoint directly to GPU...")
                state_dict = torch.load(str(checkpoint_path), map_location=device)
            else:
                raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
            
            load_time = time.time() - start_time
            logging.info(f"Loaded state dict with {len(state_dict)} parameters to GPU in {load_time:.2f}s")

            # Note: No key transformation needed here!
            # FSDP checkpoints are already in HuggingFace format.
            # vLLM's load_weights() handles internal transformations (QKV fusion, TP sharding, etc.)
            # This matches verl's pattern in fsdp_vllm.py where HF format params are passed directly.

            # Debug: Check visual.patch_embed.proj.weight shape immediately after loading
            if "visual.patch_embed.proj.weight" in state_dict:
                actual_shape = state_dict["visual.patch_embed.proj.weight"].shape
                logging.info(f"[DEBUG] Loaded visual.patch_embed.proj.weight with shape {actual_shape}")
                assert actual_shape[0] == 1280, f"Checkpoint has wrong shape for visual.patch_embed.proj.weight: {actual_shape}, expected first dim to be 1280"
            else:
                logging.warning("[DEBUG] visual.patch_embed.proj.weight not found in checkpoint")

            # Step 3: Wake up vLLM model structure (TAGGED wake_up to avoid loading old weights!)
            # Following verl pattern from fsdp_vllm.py:220-221
            # Critical: Use tagged wake_up to restore only model structure, NOT old weights
            logging.info("Waking up vLLM model structure for weight loading...")
            if self.config.free_cache_engine:
                # Use tagged wake_up if supported (vLLM 0.8.5+)
                if hasattr(self.inference_engine, 'wake_up') and "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                    self.inference_engine.wake_up(tags=["weights"])
                    logging.info("Used tagged wake_up(tags=['weights']) - model structure ready without old weights")
                else:
                    # Fallback for older vLLM versions (will restore old weights, less memory efficient)
                    self.inference_engine.wake_up()
                    logging.warning("Tagged wake_up not supported, using untagged wake_up (less memory efficient)")
            else:
                # If free_cache_engine is disabled, model is always awake
                logging.info("free_cache_engine disabled, model already awake")

            # Access vLLM's model using unified V0 engine path
            # Works for both legacy and enhanced initialization modes
            model = self._get_model_for_weight_loading()

            # Step 4: Load weights directly without tracking overhead
            # This follows the pattern from fsdp_vllm.py line 93
            weight_load_start = time.time()
            logging.info(f"Loading {len(state_dict)} parameters into vLLM model...")
            
            # Create optimized weight iterator that yields GPU tensors with non_blocking=True
            # Following the pattern from fsdp_vllm.py line 347-352
            def optimized_weight_iterator():
                for name, tensor in state_dict.items():
                    # Ensure tensor is on GPU with non_blocking transfer
                    if not tensor.is_cuda and torch.cuda.is_available():
                        tensor = tensor.to(device, non_blocking=True)
                    yield name, tensor
            
            # Load weights directly without tracking wrapper (following fsdp_vllm.py)
            loaded_params = model.load_weights(optimized_weight_iterator())

            weight_load_time = time.time() - weight_load_start
            total_time = time.time() - start_time

            logging.info(f"✓ Loaded {len(loaded_params) if loaded_params else len(state_dict)} parameters in {weight_load_time:.2f}s")
            logging.info(f"Total checkpoint loading time: {total_time:.2f}s (load: {load_time:.2f}s, weights: {weight_load_time:.2f}s)")

            # Step 5: Cleanup state_dict memory BEFORE waking up KV cache (critical!)
            # Following verl pattern from fsdp_vllm.py:228-229
            # Must free GPU memory occupied by state_dict before allocating KV cache
            logging.info("Cleaning up state_dict memory before KV cache allocation...")
            del state_dict
            torch.cuda.empty_cache()
            logging.info("State dict memory freed")

            # Step 6: Wake up KV cache allocator (if using tagged wake_up)
            # Following verl pattern from fsdp_vllm.py:232-235
            # This restores the KV cache memory allocator after weights are loaded and state_dict freed
            if self.config.free_cache_engine:
                if hasattr(self.inference_engine, 'wake_up') and "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                    self.inference_engine.wake_up(tags=["kv_cache"])
                    logging.info("KV cache allocator restored with wake_up(tags=['kv_cache'])")

            # Step 7: Flush KV cache after weight update (critical for prefix caching!)
            # Following verl pattern: reset_prefix_cache() after loading new weights
            # This ensures cached K/V tensors from old model don't contaminate new generations
            logging.info("Flushing KV cache after weight update...")
            self.inference_engine.reset_prefix_cache()
            logging.info("KV cache flushed successfully")

            logging.info(f"Successfully loaded checkpoint from {checkpoint_path}")
            
        except Exception as e:
            logging.error(f"Failed to load checkpoint {checkpoint_path}: {e}")
            raise

    def _load_hf_checkpoint(self, checkpoint_dir: Path) -> Dict[str, torch.Tensor]:
        """Load HuggingFace format checkpoint from directory (sharded safetensors format)
        
        Args:
            checkpoint_dir: Path to HuggingFace checkpoint directory
            
        Returns:
            state_dict: Dictionary of parameter names to tensors
        """
        import json
        from safetensors import safe_open
        
        # Load index file
        index_file = checkpoint_dir / "model.safetensors.index.json"
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        # Get weight map and shard files
        weight_map = index_data["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        
        logging.info(f"Loading {len(shard_files)} shard files from {checkpoint_dir}")
        
        # Load all shards
        state_dict = {}
        for shard_file in shard_files:
            shard_path = checkpoint_dir / shard_file
            logging.info(f"  Loading shard: {shard_file}")
            
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                # Load parameters that belong to this shard
                keys_in_shard = [k for k, v in weight_map.items() if v == shard_file]
                for key in keys_in_shard:
                    state_dict[key] = f.get_tensor(key)
        
        logging.info(f"Loaded {len(state_dict)} parameters from checkpoint")
        return state_dict
    
    def _load_hf_checkpoint_to_gpu(self, checkpoint_dir: Path, device) -> Dict[str, torch.Tensor]:
        """Load HuggingFace format checkpoint directly to GPU for faster loading
        
        This method loads safetensors directly to GPU memory, avoiding CPU->GPU transfer overhead.
        
        Args:
            checkpoint_dir: Path to HuggingFace checkpoint directory
            device: Target device (cuda device)
            
        Returns:
            state_dict: Dictionary of parameter names to GPU tensors
        """
        import json
        from safetensors import safe_open
        
        # Load index file
        index_file = checkpoint_dir / "model.safetensors.index.json"
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        # Get weight map and shard files
        weight_map = index_data["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        
        logging.info(f"Loading {len(shard_files)} shard files directly to GPU from {checkpoint_dir}")
        
        # Determine device parameter for safetensors
        # safetensors expects either an integer (0, 1, 2) or string ("cuda:0", "cpu")
        if torch.cuda.is_available():
            # Use integer device index for GPU (safetensors will map to cuda:N)
            device_param = torch.cuda.current_device()  # Returns integer like 0, 1, 2
        else:
            device_param = "cpu"
        
        logging.info(f"Using device parameter: {device_param} for safetensors loading")
        
        # Load all shards directly to GPU
        state_dict = {}
        for shard_file in shard_files:
            shard_path = checkpoint_dir / shard_file
            logging.info(f"  Loading shard to GPU: {shard_file}")
            
            # Use device parameter to load directly to GPU
            # safetensors expects integer for GPU (0, 1, etc.) or string "cpu"
            with safe_open(shard_path, framework="pt", device=device_param) as f:
                # Load parameters directly to GPU
                keys_in_shard = [k for k, v in weight_map.items() if v == shard_file]
                for key in keys_in_shard:
                    # get_tensor will return tensor on the specified device
                    state_dict[key] = f.get_tensor(key)
        
        logging.info(f"Loaded {len(state_dict)} parameters directly to GPU")
        return state_dict

    def _make_weight_iterator(self, state_dict: Dict[str, torch.Tensor]):
        """Convert state dict to iterator for vLLM
        
        Args:
            state_dict: Dictionary of parameter names to tensors
            
        Yields:
            Tuple of (parameter_name, tensor) for vLLM weight loading
        """
        for name, tensor in state_dict.items():
            # Debug logging for qkv weights
            if "qkv_proj" in name:
                logging.info(f"[DEBUG] Processing QKV weight: {name} with shape {tensor.shape}")
            
            # Debug assertion for vision parameters
            if "visual.patch_embed.proj.weight" in name:
                logging.info(f"[DEBUG] Yielding {name} with shape {tensor.shape} to vLLM")
                assert tensor.shape[0] == 1280, f"About to yield wrong shape for {name}: {tensor.shape}"
            
            # vLLM may expect keys without the full prefix for some models
            # Log the exact key being passed to help debug
            if self.rank == 0 and "layers.0" in name:  # Log layer 0 keys for debugging
                logging.info(f"[DEBUG] Yielding key to vLLM: {name}")
            
            yield name, tensor
