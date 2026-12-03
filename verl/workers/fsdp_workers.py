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
The main entry point to run the PPO algorithm
"""

from typing import Literal, Optional, Union
from contextlib import nullcontext

import logging
import numpy as np
import psutil
import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from codetiming import Timer
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForTokenClassification,
    AutoModelForVision2Seq,
    GenerationConfig,
    PreTrainedModel,
)
from transformers.modeling_utils import no_init_weights

from ..models.transformers.monkey_patch import apply_monkey_patch
from ..protocol import DataProto
from ..single_controller.base import Worker
from ..single_controller.base.decorator import Dispatch, register
from ..utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from ..utils.flops_counter import FlopsCounter
from ..utils.fsdp_utils import (
    get_fsdp_wrap_policy,
    get_init_fn,
    get_init_weight_context_manager,
    load_fsdp_model,
    load_fsdp_optimizer,
    offload_fsdp_model,
    offload_fsdp_optimizer,
)
from ..utils.model_utils import print_gpu_memory_usage, print_model_size
from ..utils.tokenizer import get_processor, get_tokenizer
from ..utils.torch_dtypes import PrecisionType
from ..utils.torch_functional import AnyPrecisionAdamW, get_constant_schedule_with_warmup
from .actor import DataParallelPPOActor
from .config import ActorConfig, CriticConfig, FSDPConfig, ModelConfig, OptimConfig, RefConfig, WorkerConfig
from .critic import DataParallelPPOCritic
from .rollout import vLLMRollout
from .sharding_manager import FSDPVLLMShardingManager
from .sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager

import os


class FSDPWorker(Worker):
    def __init__(
        self,
        config: WorkerConfig,
        role: Literal["actor", "critic", "rollout", "ref", "actor_rollout", "actor_rollout_ref"],
    ):
        super().__init__()
        self.config = config
        self.role = role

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

        # improve numerical stability
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_critic = self.role == "critic"
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        self._use_param_offload = False
        self._use_optimizer_offload = False
        if self._is_actor:
            self._use_param_offload = self.config.actor.offload.offload_params
            self._use_optimizer_offload = self.config.actor.offload.offload_optimizer
            self._init_config(self.config.actor, "actor")
        elif self._is_critic:
            self._use_param_offload = self.config.critic.offload.offload_params
            self._use_optimizer_offload = self.config.critic.offload.offload_optimizer
            self._init_config(self.config.critic, "critic")
        elif self._is_ref:  # NOTE: it seems that manual offload is slower than FSDP offload
            self._use_param_offload = self.config.ref.offload.offload_params
            self._init_config(self.config.ref, "ref")

    def _init_config(
        self, config: Union[ActorConfig, CriticConfig, RefConfig], role: Literal["actor", "critic", "ref"]
    ):
        world_size = dist.get_world_size()
        fsdp_size = config.fsdp.fsdp_size
        if fsdp_size <= 0 or fsdp_size >= world_size:
            self.device_mesh = init_device_mesh("cuda", mesh_shape=(world_size,), mesh_dim_names=("fsdp",))
        else:  # hsdp
            self.device_mesh = init_device_mesh(
                "cuda", mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=("ddp", "fsdp")
            )

        if config.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(
                "cuda",
                mesh_shape=(
                    world_size // config.ulysses_sequence_parallel_size,
                    config.ulysses_sequence_parallel_size,
                ),
                mesh_dim_names=("dp", "sp"),
            )
        else:
            self.ulysses_device_mesh = None

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        if not hasattr(config, "global_batch_size"):  # ref model
            return

        if self.config.rollout.n > 1:
            config.global_batch_size *= self.config.rollout.n
            self.print_rank0(f"{role} will use global batch size {config.global_batch_size}.")

        # In Ulysses sequence parallel, data parallel size = world_size / ulysses_size
        # Each device processes global_batch_size / data_parallel_size samples
        data_parallel_size = self.device_mesh.size() // config.ulysses_sequence_parallel_size
        
        # DEBUG: 添加详细的debug信息
        self.print_rank0(f"DEBUG: {role} batch size calculation:")
        self.print_rank0(f"  device_mesh.size(): {self.device_mesh.size()}")
        self.print_rank0(f"  ulysses_sequence_parallel_size: {config.ulysses_sequence_parallel_size}")
        self.print_rank0(f"  data_parallel_size: {data_parallel_size}")
        self.print_rank0(f"  global_batch_size: {config.global_batch_size}")
        
        config.global_batch_size_per_device = config.global_batch_size // data_parallel_size
        
        self.print_rank0(f"  global_batch_size_per_device: {config.global_batch_size_per_device}")
        if config.global_batch_size_per_device == 0:
            raise ValueError(f"{role} global batch size ({config.global_batch_size}) must be larger than or equal to data parallel size ({data_parallel_size}). \n\n {role} global batch size * ulysses size must be larger than num gpus.")

        # For step-level processing (step-GRPO), we handle data at step level, not trace level
        # In this case, non-divisible batch sizes are acceptable as the last micro-batch can be smaller
        use_stepwise = getattr(config, 'use_stepwise_logprob', False)
        if not use_stepwise:
            # Only enforce divisibility for trace-level processing
            if config.global_batch_size_per_device % config.micro_batch_size_per_device_for_update != 0:
                raise ValueError(f"{role} global batch size per device must be divisible by the micro batch size.")

        if (
            config.fsdp.enable_cpu_offload
            and config.global_batch_size_per_device != config.micro_batch_size_per_device_for_update
        ):
            raise ValueError(f"{role} cannot use FSDP's CPU offload when gradient accumulation is enabled.")

    def _build_model_optimizer(
        self,
        model_config: ModelConfig,
        fsdp_config: FSDPConfig,
        optim_config: Optional[OptimConfig],
        padding_free: bool = False,
        is_rollout_cluster: bool = False,
    ) -> None:
        self.tokenizer = get_tokenizer(
            model_config.tokenizer_path,
            trust_remote_code=model_config.trust_remote_code,
            use_fast=True,
        )
        self.processor = get_processor(
            model_config.tokenizer_path,
            trust_remote_code=model_config.trust_remote_code,
            use_fast=True,
        )
        self.model_config = AutoConfig.from_pretrained(
            model_config.model_path,
            trust_remote_code=model_config.trust_remote_code,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            **model_config.override_config,
        )

        try:
            self.generation_config = GenerationConfig.from_pretrained(model_config.model_path)
        except Exception:
            self.generation_config = GenerationConfig.from_model_config(self.model_config)

        self.print_rank0(f"Model config: {self.model_config}")


        if fsdp_config.torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor or self._is_critic else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(fsdp_config.torch_dtype)

        if self._is_critic:
            auto_class = AutoModelForTokenClassification
        elif type(self.model_config) in AutoModelForVision2Seq._model_mapping.keys():
            auto_class = AutoModelForVision2Seq
        else:
            auto_class = AutoModelForCausalLM

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        # New logic (aligned with latest verl) - commented out for now:
        # init_context = get_init_weight_context_manager(
        #     use_meta_tensor=not self.model_config.tie_word_embeddings, 
        #     mesh=self.device_mesh
        # )
        # with init_context():
        #     model = auto_class.from_pretrained(
        #         model_config.model_path,
        #         config=self.model_config,
        #         torch_dtype=torch_dtype,
        #         attn_implementation="flash_attention_2",
        #         device_map="cpu" if fsdp_config.enable_rank0_init else "cuda",
        #         low_cpu_mem_usage=True,
        #         trust_remote_code=model_config.trust_remote_code,
        #     )

        # Original logic (restored):
        if (not fsdp_config.enable_rank0_init) or self.device_mesh.get_local_rank("fsdp") == 0:
            model = auto_class.from_pretrained(
                model_config.model_path,
                config=self.model_config,
                torch_dtype=torch_dtype,
                attn_implementation="flash_attention_2",
                device_map="cpu" if fsdp_config.enable_rank0_init else "cuda",
                low_cpu_mem_usage=True,
                trust_remote_code=model_config.trust_remote_code,
            )
        else:
            with no_init_weights(), init_empty_weights():
                # NOTE: from_config doesn't support extra kwargs for AutoModelForVision2Seq
                # in transformers >= 4.54.0. We need to:
                # 1. Set attn_implementation in config object directly
                # 2. Create model from config only
                # 3. Convert dtype after creation

                # Set attention implementation in config
                if hasattr(self.model_config, '_attn_implementation'):
                    self.model_config._attn_implementation = "flash_attention_2"

                # Create model from config (no extra parameters)
                model = auto_class.from_config(self.model_config)

        assert isinstance(model, PreTrainedModel)  # lint
        model.tie_weights()  # avoid hanging
        model = model.to(torch_dtype)
        
        # Apply monkey patch after model creation but before FSDP wrapping
        if padding_free:
            # Determine ulysses sequence parallel size based on role
            if self._is_actor:
                ulysses_sp_size = self.config.actor.ulysses_sequence_parallel_size
            elif self._is_critic:
                ulysses_sp_size = self.config.critic.ulysses_sequence_parallel_size
            elif self._is_ref:
                ulysses_sp_size = self.config.ref.ulysses_sequence_parallel_size
            else:
                ulysses_sp_size = 1  # Default fallback
                
            try:
                # Apply latest VERL monkey patch with configured parameters
                apply_monkey_patch(
                    model=model,
                    ulysses_sp_size=ulysses_sp_size,
                    use_remove_padding=True,
                    use_fused_kernels=model_config.use_fused_kernels,
                    fused_kernels_backend=model_config.fused_kernels_backend
                )
                self.print_rank0(f"Latest VERL monkey patch applied for {self.model_config.model_type} with ulysses_sp_size={ulysses_sp_size}")
            except Exception as e:
                # CRITICAL: If monkey patch fails, we MUST raise an error
                # Otherwise, features like temperature parameter won't work
                self.print_rank0(f"ERROR: Failed to apply monkey patch: {e}")
                self.print_rank0(f"This is a critical error - the model requires the monkey patch for proper operation")
                self.print_rank0(f"Check your ulysses_sp_size configuration - it must divide evenly into num_attention_heads")
                raise RuntimeError(f"Critical monkey patch failure: {e}")

        if model_config.enable_gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if not (self._is_actor or self._is_critic):
            model.requires_grad_(False)

        if model_config.freeze_vision_tower:
            if hasattr(model, "visual"):
                model.visual.requires_grad_(False)
                fsdp_config.use_orig_params = True
                self.print_rank0("Vision tower is set to not trainable.")
            else:
                self.print_rank0("No vision tower found.")

        dist.barrier()
        print_model_size(model)
        print_gpu_memory_usage("After huggingface model init")
        mixed_precision = MixedPrecision(
            param_dtype=PrecisionType.to_dtype(fsdp_config.mp_param_dtype),
            reduce_dtype=PrecisionType.to_dtype(fsdp_config.mp_reduce_dtype),
            buffer_dtype=PrecisionType.to_dtype(fsdp_config.mp_buffer_dtype),
        )
        auto_wrap_policy = get_fsdp_wrap_policy(model)
        self.print_rank0(f"FSDP wrap policy: {auto_wrap_policy}.")

        if self.device_mesh.ndim == 2:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.HYBRID_SHARD
            else:
                sharding_strategy = ShardingStrategy._HYBRID_SHARD_ZERO2
        else:
            if fsdp_config.enable_full_shard:
                sharding_strategy = ShardingStrategy.FULL_SHARD
            else:
                sharding_strategy = ShardingStrategy.SHARD_GRAD_OP

        if fsdp_config.enable_cpu_offload:
            cpu_offload = CPUOffload(offload_params=True)
        else:
            cpu_offload = None

        if fsdp_config.enable_rank0_init:
            sync_module_states = True
            param_init_fn = get_init_fn(model, device="cuda") if self.rank != 0 else None
        else:
            sync_module_states = False
            param_init_fn = None

        self.fsdp_module = FSDP(
            model,
            sharding_strategy=sharding_strategy,
            cpu_offload=cpu_offload,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision,
            param_init_fn=param_init_fn,
            device_id=torch.cuda.current_device(),
            sync_module_states=sync_module_states,
            forward_prefetch=False,
            use_orig_params=fsdp_config.use_orig_params,
            device_mesh=self.device_mesh,
        )
        print_gpu_memory_usage("After FSDP module init")

        # Debug: Check optimizer creation conditions
        self.print_rank0(f"\n🔍 Optimizer Creation Debug:")
        self.print_rank0(f"  is_rollout_cluster: {is_rollout_cluster}")
        self.print_rank0(f"  self._is_actor: {self._is_actor}")
        self.print_rank0(f"  self._is_critic: {self._is_critic}")
        self.print_rank0(f"  optim_config: {optim_config}")
        if optim_config:
            self.print_rank0(f"  optim_config.lr: {optim_config.lr}")
            self.print_rank0(f"  optim_config.strategy: {optim_config.strategy}")
            self.print_rank0(f"  optim_config.lr_warmup_ratio: {optim_config.lr_warmup_ratio}")
            if hasattr(optim_config, 'training_steps'):
                self.print_rank0(f"  optim_config.training_steps: {optim_config.training_steps}")

        if not is_rollout_cluster and (self._is_actor or self._is_critic):
            self.print_rank0(f"✅ Creating optimizer with lr={optim_config.lr}")
            if optim_config.strategy == "adamw":
                self.optimizer = torch.optim.AdamW(
                    self.fsdp_module.parameters(),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                    fused=True,
                )
            elif optim_config.strategy == "adamw_bf16":
                self.optimizer = AnyPrecisionAdamW(
                    self.fsdp_module.parameters(),
                    lr=optim_config.lr,
                    betas=optim_config.betas,
                    weight_decay=optim_config.weight_decay,
                )
            else:
                raise NotImplementedError(f"Optimizer {optim_config.strategy} not supported.")

            num_warmup_steps = int(optim_config.lr_warmup_ratio * optim_config.training_steps)
            self.lr_scheduler = get_constant_schedule_with_warmup(
                optimizer=self.optimizer, num_warmup_steps=num_warmup_steps
            )
            
            # Debug: Check initial learning rate after scheduler creation
            initial_lr = self.lr_scheduler.get_last_lr()[0]
            self.print_rank0(f"✅ Created lr_scheduler:")
            self.print_rank0(f"  num_warmup_steps: {num_warmup_steps}")
            self.print_rank0(f"  training_steps: {optim_config.training_steps}")
            self.print_rank0(f"  initial lr from scheduler: {initial_lr}")
            self.print_rank0(f"  optimizer lr: {self.optimizer.param_groups[0]['lr']}")
            
            print_gpu_memory_usage("After optimizer init")
        else:
            self.optimizer, self.lr_scheduler = None, None
        

    def _build_rollout(self) -> None:
        tp_size = self.config.rollout.tensor_parallel_size
        dp_size = self.world_size // tp_size
        assert self.world_size % tp_size == 0, (
            f"rollout world size: {self.world_size} is not divisible by tp size: {tp_size}"
        )
        rollout_device_mesh = init_device_mesh("cuda", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))
        self.rollout = vLLMRollout(
            model_path=self.config.actor.model.model_path,
            config=self.config.rollout,
            tokenizer=self.tokenizer,
        )
        self.rollout_sharding_manager = FSDPVLLMShardingManager(
            module=self.fsdp_module,
            inference_engine=self.rollout.inference_engine,
            device_mesh=rollout_device_mesh,
            offload_enabled=self.config.rollout.enable_vllm_offload,
        )
        print_gpu_memory_usage("After vllm init")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        if self._is_critic:
            model_config = self.config.critic.model
            fsdp_config = self.config.critic.fsdp
            optim_config = self.config.critic.optim
            padding_free = self.config.critic.padding_free
            role = "critic"
        elif self._is_actor:
            model_config = self.config.actor.model
            fsdp_config = self.config.actor.fsdp
            optim_config = self.config.actor.optim
            padding_free = self.config.actor.padding_free
            role = "actor"
        elif self._is_ref:
            model_config = self.config.actor.model
            fsdp_config = self.config.ref.fsdp
            optim_config = None
            padding_free = self.config.ref.padding_free
            role = "ref"
        else:
            raise ValueError(f"Unknown role {role}.")

        if self._is_actor or self._is_critic or self._is_ref:
            self._build_model_optimizer(
                model_config=model_config,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                padding_free=padding_free,
            )
            if self._use_param_offload:
                offload_fsdp_model(self.fsdp_module)
                print_gpu_memory_usage(f"After offload {role} model during init")

            if self._use_optimizer_offload:
                offload_fsdp_optimizer(optimizer=self.optimizer)
                print_gpu_memory_usage(f"After offload {role} optimizer during init")

        if self._is_actor:
            self.actor = DataParallelPPOActor(
                config=self.config.actor,
                actor_module=self.fsdp_module,
                actor_optimizer=self.optimizer,
            )

        if self._is_critic:
            self.critic = DataParallelPPOCritic(
                config=self.config,
                critic_module=self.fsdp_module,
                critic_optimizer=self.optimizer,
            )

        if self._is_rollout:
            self._build_rollout()
            # only for actor_rollout_ref

        if self._is_ref:
            self.ref_policy = DataParallelPPOActor(
                config=self.config.ref,
                actor_module=self.fsdp_module,
            )

        if self._is_actor or self._is_critic:
            self.flops_counter = FlopsCounter(self.model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.fsdp_module,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                config=self.config,  # Pass config for path resolution
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, path: str, save_optimizer: bool = True):
        assert self._is_actor or self._is_critic
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        print("fsdp module loaded")

        self.checkpoint_manager.save_checkpoint(path, save_optimizer=save_optimizer)
        dist.barrier()
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, path: str):
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        self.checkpoint_manager.load_checkpoint(path)
        dist.barrier()
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:  # avoid OOM in resuming
            offload_fsdp_optimizer(self.optimizer)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        assert self._is_actor
        data = data.to(torch.cuda.current_device())

        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        # 增强的Position IDs预处理集成
        with self.ulysses_sharding_manager:
            # Position IDs预处理现在集成在sharding manager中
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            # Route to update_policy_with_obs_messages if obs_messages reconstruction is enabled
            use_reconstruction = getattr(self.config.actor, 'use_obs_messages_reconstruction', False)

            if use_reconstruction:
                with Timer(name="update_policy_with_obs_messages", logger=None) as timer:
                    metrics = self.actor.update_policy_with_obs_messages(data=data)
            else:
                with Timer(name="update_policy", logger=None) as timer:
                    metrics = self.actor.update_policy(data=data)

            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu_actor"] = (
                estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
            )
            metrics["perf/max_memory_allocated_gb"] = (
                torch.cuda.max_memory_allocated() - self.rollout_sharding_manager.freed_bytes
            ) / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = (
                torch.cuda.max_memory_reserved() - self.rollout_sharding_manager.freed_bytes
            ) / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            # Debug: Check lr before and after step
            lr_before = self.lr_scheduler.get_last_lr()[0]
            self.lr_scheduler.step()
            lr_after = self.lr_scheduler.get_last_lr()[0]
            
            if self.rank == 0:
                print(f"\n📊 Learning Rate Debug:")
                print(f"  LR before scheduler.step(): {lr_before}")
                print(f"  LR after scheduler.step(): {lr_after}")
                print(f"  Optimizer LR: {self.optimizer.param_groups[0]['lr']}")
            
            metrics["actor/lr"] = lr_after

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            output = DataProto(
                non_tensor_batch={
                    key: np.array([value] if np.isscalar(value) else value) for key, value in metrics.items()
                }
            )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_generate_sequences(self):
        assert self._is_rollout
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)
        
        self.rollout_sharding_manager.__enter__()
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_generate_sequences(self):
        assert self._is_rollout
        self.rollout_sharding_manager.__exit__(None, None, None)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        assert self._is_rollout

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id
            if self.generation_config is not None
            else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id
            if self.generation_config is not None
            else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        
        # 增强rollout的Position IDs处理
        # 注意：rollout使用FSDP+vLLM sharding manager，而不是Ulysses sharding manager
        # 但我们仍需要确保Position IDs的正确预处理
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

        # if use_rollout_sharding_manager:
        if False:
            if self._use_param_offload:
                load_fsdp_model(self.fsdp_module)

            with self.rollout_sharding_manager:
                # after parameters sync with rollout, offload actor model to CPU
                if self._use_param_offload:
                    offload_fsdp_model(self.fsdp_module)

                if self._use_optimizer_offload:
                    offload_fsdp_optimizer(optimizer=self.optimizer)

                prompts = self.rollout_sharding_manager.preprocess_data(prompts)
                output = self.rollout.generate_sequences(prompts=prompts)
                output = self.rollout_sharding_manager.postprocess_data(output)
        else:
            prompts = self.rollout_sharding_manager.preprocess_data(prompts)
            output = self.rollout.generate_sequences(prompts=prompts)
            output = self.rollout_sharding_manager.postprocess_data(output)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_probs(self, data: DataProto):
        assert self._is_actor
        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob with enhanced Position IDs preprocessing
        with self.ulysses_sharding_manager:
            # Position IDs现在通过统一的管理器进行预处理
            data = self.ulysses_sharding_manager.preprocess_data(data)
            log_probs, _ = self.actor.compute_log_prob(data=data)  # Discard entropy for centralized path
            output = DataProto.from_dict(
                tensors={"old_log_probs": log_probs}, meta_info={"temperature": self.config.rollout.temperature}
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1:
            self.fsdp_module._handle.reshard(True)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_probs(self, data: DataProto):
        assert self._is_ref
        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        data.meta_info["temperature"] = self.config.rollout.temperature
        with self.ulysses_sharding_manager:
            # 统一的Position IDs预处理现在在sharding manager中处理
            data = self.ulysses_sharding_manager.preprocess_data(data)
            ref_log_probs, _ = self.ref_policy.compute_log_prob(data=data)  # Discard entropy for ref policy
            output = DataProto.from_dict(tensors={"ref_log_probs": ref_log_probs})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1:
            self.fsdp_module._handle.reshard(True)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        assert self._is_critic
        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        with self.ulysses_sharding_manager:
            # Critic模型同样使用统一的Position IDs预处理
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        data = data.to(torch.cuda.current_device())
        if self._use_param_offload:
            load_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            # Critic更新时也使用相同的Position IDs预处理逻辑
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)

            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu_critic"] = (
                estimated_flops * self.config.actor.ppo_epochs / (promised_flops * self.world_size)
            )

            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            output = DataProto(
                non_tensor_batch={
                    metric: np.array([value] if np.isscalar(value) else value) for metric, value in metrics.items()
                }
            )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        return output
