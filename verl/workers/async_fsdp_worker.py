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
A specialized FSDP worker for the asynchronous, standalone rollout cluster.
"""

from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal
import logging

import numpy as np
import ray

from ..protocol import DataProto
from ..single_controller.base.decorator import Dispatch, register, Execute
from ..utils.flops_counter import FlopsCounter
from ..utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from ..utils.checkpoint.azure_fsdp_checkpoint_manager import AzureFSDPCheckpointManager
from ..communication.azure_storage_backend import AzureStorageBackend
from ..utils.fsdp_utils import load_fsdp_model, offload_fsdp_model, load_fsdp_optimizer, offload_fsdp_optimizer
from .actor import DataParallelPPOActor
from .critic import DataParallelPPOCritic
from .fsdp_workers import FSDPWorker
import torch

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..protocol import DataProto


class AsyncFSDPWorker(FSDPWorker):
    """
    Worker optimized for async mode training cluster.
    Used exclusively for training - rollout is handled by vLLMRolloutActor.
    Inherits from FSDPWorker and overrides to skip rollout engine initialization.
    """
    def __init__(
        self,
        config,
        role: Literal["actor", "critic", "rollout", "ref", "actor_rollout", "actor_rollout_ref"],
    ):
        # For trainer clusters, use full parent initialization
        super().__init__(config, role)
        
        # Initialize state tracking for GPU memory management
        # Parameters are on GPU after model initialization
        self._params_on_gpu = True


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        Initializes the worker for training only.
        """
        # Full init for the trainer cluster, but without the vLLM engine.
        context = self.ulysses_sharding_manager.patch_model() if self._is_actor or self._is_critic else nullcontext()
        with context:
            if self._is_actor:
                self._build_model_optimizer(
                    self.config.actor.model, self.config.actor.fsdp, self.config.actor.optim, padding_free=self.config.actor.padding_free
                )
            elif self._is_critic:
                self._build_model_optimizer(
                    self.config.critic.model, self.config.critic.fsdp, self.config.critic.optim, padding_free=self.config.critic.padding_free
                )
            elif self._is_ref:
                self._build_model_optimizer(
                    self.config.ref.model, self.config.ref.fsdp, optim_config=None, padding_free=self.config.ref.padding_free
                )

            # NOTE: self._build_rollout() is intentionally omitted for the trainer worker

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

            # Initialize flops_counter and checkpoint_manager for trainer mode (matching parent FSDPWorker)
            if self._is_actor or self._is_critic:
                self.flops_counter = FlopsCounter(self.model_config)
                # Note: Do NOT offload here - model needs to be on GPU for initial checkpoint saving
                
                # Create checkpoint manager based on storage backend
                if hasattr(self.config, 'storage') and self.config.storage and self.config.storage.backend == "azure":
                    # Azure checkpoint manager now handles both local and Azure operations
                    azure_backend = AzureStorageBackend(self.config.storage.azure)
                    self.checkpoint_manager = AzureFSDPCheckpointManager(
                        model=self.fsdp_module,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        processing_class=self.processor if self.processor is not None else self.tokenizer,
                        azure_storage_backend=azure_backend,
                        temp_dir=self.config.storage.azure.temp_dir,
                        actor=self.actor if hasattr(self, 'actor') else None,  # Pass actor for L2 verification
                        config=self.config,  # Pass config for path resolution
                    )
                    # Always use merged checkpoint mode for training
                    should_merge = True
                    self.checkpoint_manager.set_merge_mode(should_merge)
                    
                    # AzureFSDPCheckpointManager now internally handles local operations via composition
                    # No need for separate local_checkpoint_manager
                    self.local_checkpoint_manager = self.checkpoint_manager
                else:
                    print(f"[AsyncFSDPWorker Trainer] Creating standard FSDPCheckpointManager (filesystem backend)")
                    self.checkpoint_manager = FSDPCheckpointManager(
                        model=self.fsdp_module,
                        optimizer=self.optimizer,
                        lr_scheduler=self.lr_scheduler,
                        processing_class=self.processor if self.processor is not None else self.tokenizer,
                        config=self.config,  # Pass config for path resolution
                    )
                    # For filesystem backend, use same manager for both (backward compatibility)
                    self.local_checkpoint_manager = self.checkpoint_manager
                
                # Print checkpoint manager type for rank 0
                import torch.distributed as dist
                rank = dist.get_rank() if dist.is_initialized() else 0
                if rank == 0:
                    print(f"[AsyncFSDPWorker Trainer Rank 0] Checkpoint manager type: {type(self.checkpoint_manager).__name__}")
                    print(f"[AsyncFSDPWorker Trainer Rank 0] Checkpoint manager instance: {self.checkpoint_manager}")

    
    def get_checkpoint_manager_info(self):
        """Debug method to get checkpoint manager information"""
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else 0
        
        info = {
            "rank": rank,
            "has_checkpoint_manager": hasattr(self, 'checkpoint_manager'),
            "checkpoint_manager_type": type(self.checkpoint_manager).__name__ if hasattr(self, 'checkpoint_manager') else None,
            "is_azure": isinstance(self.checkpoint_manager, AzureFSDPCheckpointManager) if hasattr(self, 'checkpoint_manager') else False,
            "has_storage_config": hasattr(self.config, 'storage'),
            "storage_backend": self.config.storage.backend if hasattr(self.config, 'storage') and self.config.storage else None,
            "checkpoint_mode": "merged",  # Always use merged checkpoints
        }
        
        # if rank == 0:
        #     print(f"[AsyncFSDPWorker] Checkpoint Manager Debug Info: {info}")
        
        return info

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data) -> "DataProto":
        """
        Override parent update_actor() for simplified training without performance monitoring.

        Args:
            data: Flat DataProto containing tensors for policy update.
        """
        # Trainer mode: simplified implementation without performance monitoring
        # Check both config flag and runtime state (model may be offloaded via offload_parameters_to_cpu)
        needs_reload = self._use_param_offload or (hasattr(self, '_params_on_gpu') and not self._params_on_gpu)
        if needs_reload:
            load_fsdp_model(self.fsdp_module)
            self._params_on_gpu = True

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            # Routing logic based on reconstruction strategy
            use_worker_reconstruction = getattr(self.config.actor, 'use_obs_messages_reconstruction', False)

            if use_worker_reconstruction:
                # WORKER RECONSTRUCTION PATH:
                # Data has obs_messages, reconstruction happens in update_policy_with_obs_messages
                # Skip data.to(GPU) here - keep data on CPU for per-micro-batch GPU moves to avoid OOM
                # update_policy_with_obs_messages will:
                #   1. Reconstruct pixel_values on CPU
                #   2. Compute old_log_probs with per-micro-batch GPU moves
                #   3. Run training loop with per-micro-batch GPU moves
                # Peak memory = 1 micro-batch + activations (NOT full batch)
                metrics = self.actor.update_policy_with_obs_messages(data=data)
            else:
                # NON-RECONSTRUCTION PATH:
                # Data already has multi_modal_inputs (from rollout)
                # and old_log_probs already computed by trainer
                # Follow standard flow: move all data to GPU, then update_policy
                data = data.to(torch.cuda.current_device())

                # Device consistency assertions
                expected_device = torch.cuda.current_device()

                # Assert batch tensors are on expected GPU device
                if data.batch is not None:
                    for key, tensor in data.batch.items():
                        if isinstance(tensor, torch.Tensor):
                            assert tensor.device.type == 'cuda' and tensor.device.index == expected_device, \
                                f"Device mismatch in batch[{key}]: expected cuda:{expected_device}, got {tensor.device}"

                # Assert multi_modal_inputs tensors are on expected GPU device
                if "multi_modal_inputs" in data.non_tensor_batch:
                    for i, item in enumerate(data.non_tensor_batch["multi_modal_inputs"]):
                        if isinstance(item, dict):
                            for sub_key, sub_value in item.items():
                                if isinstance(sub_value, torch.Tensor):
                                    assert sub_value.device.type == 'cuda' and sub_value.device.index == expected_device, \
                                        f"Device mismatch in multi_modal_inputs[{i}][{sub_key}]: expected cuda:{expected_device}, got {sub_value.device}"

                metrics = self.actor.update_policy(data=data)

            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr

            # Extract old_log_probs and entropy tensors if present (worker reconstruction path)
            old_log_probs_tensor = None
            entropy_tensor = None
            if "_old_log_probs_tensor" in metrics:
                old_log_probs_tensor = metrics.pop("_old_log_probs_tensor")
                logging.info(f"[Worker Reconstruction] Extracted old_log_probs tensor for return (shape: {old_log_probs_tensor.shape})")
            if "_entropy_tensor" in metrics:
                entropy_tensor = metrics.pop("_entropy_tensor")
                logging.info(f"[Worker Reconstruction] Extracted entropy tensor for return (shape: {entropy_tensor.shape})")

            # Metrics should be in non_tensor_batch instead of meta_info, as DataProto not concat meta_info.
            # For worker reconstruction mode, use skip_consistency_check flag to bypass batch size validation
            # (old_log_probs is per-sample with batch_size=N, metrics are aggregated scalars with length=1)
            if old_log_probs_tensor is not None or entropy_tensor is not None:
                tensors_dict = {}
                if old_log_probs_tensor is not None:
                    tensors_dict["old_log_probs"] = old_log_probs_tensor
                if entropy_tensor is not None:
                    tensors_dict["entropy"] = entropy_tensor
                output = DataProto.from_dict(
                    tensors=tensors_dict,
                    non_tensors={
                        key: np.array([value] if np.isscalar(value) else value)
                        for key, value in metrics.items()
                    },
                    meta_info={"skip_consistency_check": True}
                )
            else:
                output = DataProto(
                    non_tensor_batch={
                        key: np.array([value] if np.isscalar(value) else value)
                        for key, value in metrics.items()
                    }
                )

        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor_with_sft(self, ppo_data: "DataProto", sft_data: "DataProto") -> "DataProto":
        """
        Dual-loop update with both PPO and SFT data.

        Args:
            ppo_data: DataProto for PPO update (agent trajectories)
            sft_data: DataProto for SFT update (expert trajectories)

        Returns:
            DataProto with combined metrics from both updates
        """
        # Ensure parameters and optimizer are on GPU
        # Check both config flag and runtime state (model may be offloaded via offload_parameters_to_cpu)
        needs_reload = self._use_param_offload or (hasattr(self, '_params_on_gpu') and not self._params_on_gpu)
        if needs_reload:
            load_fsdp_model(self.fsdp_module)
            self._params_on_gpu = True

        if self._use_optimizer_offload:
            load_fsdp_optimizer(optimizer=self.optimizer)

        with self.ulysses_sharding_manager:
            # Preprocess and move both data to GPU
            ppo_data = self.ulysses_sharding_manager.preprocess_data(data=ppo_data)
            ppo_data = ppo_data.to(torch.cuda.current_device())

            sft_data = self.ulysses_sharding_manager.preprocess_data(data=sft_data)
            sft_data = sft_data.to(torch.cuda.current_device())

            # Call actor's dual-loop update method
            metrics = self.actor.update_policy_with_sft(ppo_data=ppo_data, sft_data=sft_data)

            # Step learning rate scheduler (once per update)
            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr

            # Extract old_log_probs and entropy tensors if present (worker reconstruction path)
            old_log_probs_tensor = None
            entropy_tensor = None
            if "_old_log_probs_tensor" in metrics:
                old_log_probs_tensor = metrics.pop("_old_log_probs_tensor")
                logging.info(f"[Dual-loop Worker Reconstruction] Extracted old_log_probs tensor for return (shape: {old_log_probs_tensor.shape})")
            if "_entropy_tensor" in metrics:
                entropy_tensor = metrics.pop("_entropy_tensor")
                logging.info(f"[Dual-loop Worker Reconstruction] Extracted entropy tensor for return (shape: {entropy_tensor.shape})")

            # Package metrics into DataProto
            # For worker reconstruction mode, include old_log_probs and entropy in batch
            if old_log_probs_tensor is not None or entropy_tensor is not None:
                tensors_dict = {}
                if old_log_probs_tensor is not None:
                    tensors_dict["old_log_probs"] = old_log_probs_tensor
                if entropy_tensor is not None:
                    tensors_dict["entropy"] = entropy_tensor
                output = DataProto.from_dict(
                    tensors=tensors_dict,
                    non_tensors={
                        key: np.array([value] if np.isscalar(value) else value)
                        for key, value in metrics.items()
                    },
                    meta_info={"skip_consistency_check": True}
                )
            else:
                output = DataProto(
                    non_tensor_batch={
                        key: np.array([value] if np.isscalar(value) else value) for key, value in metrics.items()
                    }
                )

        # Offload back to CPU if configured
        if self._use_param_offload:
            offload_fsdp_model(self.fsdp_module)

        if self._use_optimizer_offload:
            offload_fsdp_optimizer(optimizer=self.optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor_sft_only(self, sft_data: "DataProto") -> "DataProto":
        """
        SFT-only update without PPO (for SFT-only training mode).

        Args:
            sft_data: DataProto for SFT update (expert trajectories)

        Returns:
            DataProto with metrics from SFT update
        """
        # SFT-only mode: model stays on GPU throughout training
        # No parameter offloading needed since we're not coordinating with rollout cluster

        with self.ulysses_sharding_manager:
            # Preprocess and move data to GPU
            sft_data = self.ulysses_sharding_manager.preprocess_data(data=sft_data)
            sft_data = sft_data.to(torch.cuda.current_device())

            # Call actor's SFT-only update method
            metrics = self.actor.update_policy_sft_only(sft_data=sft_data)

            # Step learning rate scheduler (once per update)
            self.lr_scheduler.step()
            lr = self.lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr

            # Package metrics into DataProto
            output = DataProto(
                non_tensor_batch={
                    key: np.array([value] if np.isscalar(value) else value) for key, value in metrics.items()
                }
            )

        # SFT-only mode: DO NOT offload parameters
        # Model stays on GPU for continuous training (no rollout coordination)

        output = output.to("cpu")
        return output

    def load_parameters_to_gpu(self):
        """Load model parameters from CPU to GPU for dynamic memory management"""
        try:
            # Track current state to avoid redundant operations
            if hasattr(self, '_params_on_gpu') and self._params_on_gpu:
                logging.info("Parameters already on GPU, skipping load")
                return {"status": "already_loaded"}
            
            # Load FSDP model parameters to GPU
            if hasattr(self, 'fsdp_module') and self.fsdp_module is not None:
                load_fsdp_model(self.fsdp_module)
                logging.info("Loaded FSDP model parameters to GPU")
            
            # Load optimizer state to GPU if exists
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                load_fsdp_optimizer(self.optimizer)
                logging.info("Loaded optimizer state to GPU")
            
            # Update state tracking
            self._params_on_gpu = True
            
            return {"status": "success", "message": "Parameters loaded to GPU"}
            
        except Exception as e:
            logging.error(f"Failed to load parameters to GPU: {e}")
            return {"status": "error", "message": str(e)}
    
    def offload_parameters_to_cpu(self):
        """Offload model parameters from GPU to CPU for dynamic memory management"""
        try:
            # Track current state to avoid redundant operations
            if hasattr(self, '_params_on_gpu') and not self._params_on_gpu:
                logging.info("Parameters already on CPU, skipping offload")
                return {"status": "already_offloaded"}
            
            # Offload FSDP model parameters to CPU
            if hasattr(self, 'fsdp_module') and self.fsdp_module is not None:
                offload_fsdp_model(self.fsdp_module)
                logging.info("Offloaded FSDP model parameters to CPU")
            
            # Offload optimizer state to CPU if exists
            if hasattr(self, 'optimizer') and self.optimizer is not None:
                offload_fsdp_optimizer(self.optimizer)
                logging.info("Offloaded optimizer state to CPU")
            
            # Update state tracking
            self._params_on_gpu = False
            
            return {"status": "success", "message": "Parameters offloaded to CPU"}
            
        except Exception as e:
            logging.error(f"Failed to offload parameters to CPU: {e}")
            return {"status": "error", "message": str(e)}


@ray.remote
class AsyncFSDPWorkerWrapper:
    """
    Ray Actor wrapper for AsyncFSDPWorker, used in training cluster only.
    Rollout cluster uses vLLMRolloutActor directly.
    """

    def __init__(self, config, role: str = "actor_rollout"):
        # Configure logging for this Ray worker process
        # Each Ray worker is a separate Python process and needs its own logging setup
        import logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - [%(levelname)s] - [%(name)s] - %(message)s",
            force=True  # Override any existing configuration
        )

        # Import here to avoid circular import issues
        import os

        # Handle register center creation for trainer cluster
        from ..single_controller.base.register_center.ray import create_worker_group_register_center

        rank = int(os.environ.get("RANK", 0))
        worker_group_prefix = os.environ.get("WG_PREFIX", None)

        if rank == 0 and worker_group_prefix is not None:
            # Create register center for rank 0 worker in trainer cluster
            register_center_name = f"{worker_group_prefix}_register_center"

            # Get available master address and port
            import socket
            def get_available_master_addr_port():
                hostname = socket.gethostname()
                master_addr = socket.gethostbyname(hostname)
                sock = socket.socket()
                sock.bind(('', 0))
                master_port = str(sock.getsockname()[1])
                sock.close()
                return master_addr, master_port

            master_addr, master_port = get_available_master_addr_port()
            rank_zero_info = {
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": master_port,
            }

            # Create the register center actor
            self.register_center = create_worker_group_register_center(
                name=register_center_name,
                info=rank_zero_info
            )
            os.environ.update(rank_zero_info)

        # Config should be WorkerConfig for trainer cluster
        worker_config = config
        print(f"[AsyncFSDPWorkerWrapper] Using WorkerConfig for trainer cluster")

        # Use AsyncFSDPWorker for training
        self.worker = AsyncFSDPWorker(
            config=worker_config,
            role=role,
        )

        # HACK: In the full trainer, a dynamic wrapper class adds a `patch_model`
        # method to the sharding manager. We replicate that behavior here manually
        # for our standalone rollout script. The `patch_model` method is expected
        # to return a context manager, and the sharding manager itself is one.
        if hasattr(self.worker, 'ulysses_sharding_manager') and self.worker.ulysses_sharding_manager is not None:
            def patch_model_hack():
                return self.worker.ulysses_sharding_manager
            self.worker.ulysses_sharding_manager.patch_model = patch_model_hack

    def get_rank(self):
        return ray.get_runtime_context().get_worker_id()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        return self.worker.init_model()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, path: str):
        return self.worker.load_checkpoint(path)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_local_checkpoint(self, path: str):
        """Load checkpoint locally - now delegated to main checkpoint manager"""
        # Since AzureFSDPCheckpointManager now composes FSDPCheckpointManager,
        # it can handle local loading directly
        return self.worker.checkpoint_manager.load_checkpoint(path)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_local_checkpoint(self, path: str, save_optimizer: bool = True, max_checkpoints_to_keep: int = 3):
        """
        Save FSDP checkpoint locally ONLY without any cloud upload.
        Used for local recovery checkpoints.
        """
        # Check if checkpoint manager has save_fsdp_checkpoint method (AzureFSDPCheckpointManager)
        if hasattr(self.worker.checkpoint_manager, 'save_fsdp_checkpoint'):
            # Use dedicated FSDP local save
            return self.worker.checkpoint_manager.save_fsdp_checkpoint(path, save_optimizer=save_optimizer, max_checkpoints_to_keep=max_checkpoints_to_keep)
        else:
            # For filesystem backend (FSDPCheckpointManager), regular save is already local-only
            return self.worker.checkpoint_manager.save_checkpoint(path, save_optimizer=save_optimizer, max_checkpoints_to_keep=max_checkpoints_to_keep)
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_merged_checkpoint(self, azure_path: str, save_optimizer: bool = False):
        """
        Merge FSDP checkpoint and save locally (no upload).
        Returns the local path to the merged checkpoint.
        """
        if hasattr(self.worker.checkpoint_manager, 'save_merged_checkpoint'):
            return self.worker.checkpoint_manager.save_merged_checkpoint(azure_path, save_optimizer=save_optimizer)
        else:
            # For filesystem backend, no merging needed
            logger.warning("save_merged_checkpoint called but not available for filesystem backend")
            return None

    # Allow all workers to enter; node leaders handle FSDP upload; rank 0 handles merged upload.
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def upload_checkpoints(self, fsdp_local_path: str = None, merged_local_path: str = None,
                         azure_base_path: str = None, upload_fsdp: bool = False):
        """
        Upload checkpoints to Azure. Can upload FSDP and/or merged checkpoints in parallel.
        """
        if hasattr(self.worker.checkpoint_manager, 'upload_checkpoints'):
            return self.worker.checkpoint_manager.upload_checkpoints(
                fsdp_local_path=fsdp_local_path,
                merged_local_path=merged_local_path,
                azure_base_path=azure_base_path,
                upload_fsdp=upload_fsdp
            )
        else:
            # For filesystem backend, no upload needed
            logger.info("upload_checkpoints called but not applicable for filesystem backend")
            return {'fsdp_uploaded': False, 'merged_uploaded': False}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_checkpoint_manager_info(self):
        """Debug method to get checkpoint manager information"""
        if hasattr(self.worker, 'get_checkpoint_manager_info'):
            return self.worker.get_checkpoint_manager_info()
        else:
            return {"error": "get_checkpoint_manager_info not available"}
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_parameters_to_gpu(self):
        """Load model parameters from CPU to GPU for dynamic memory management"""
        return self.worker.load_parameters_to_gpu()
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def offload_parameters_to_cpu(self):
        """Offload model parameters from GPU to CPU for dynamic memory management"""
        return self.worker.offload_parameters_to_cpu()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def cleanup_old_local_checkpoints(self, max_keep: int = 3):
        """
        Trigger cleanup of old LOCAL FSDP checkpoints through WorkerGroup.
        Only affects local storage - Azure has unlimited space.
        Can be called independently of save operations.
        """
        if not hasattr(self.worker, 'checkpoint_manager'):
            raise RuntimeError(f"Checkpoint manager not initialized for worker")

        # This only cleans up local FSDP checkpoints, not Azure
        # The method already implements per-node deduplication (rank % gpu_per_node == 0)
        return self.worker.checkpoint_manager._cleanup_old_checkpoints_if_needed(max_keep)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def cleanup_local_checkpoints_based_on_step(self, local_checkpoint_dir: str, max_step: int):
        """
        Cleanup local FSDP checkpoints that exceed a specific step.
        Called after entry node determines the safe checkpoint version.
        Delegates to checkpoint manager which handles per-node deduplication.

        Args:
            local_checkpoint_dir: Directory containing local FSDP checkpoints
            max_step: Maximum checkpoint step to keep (delete anything higher)
        """
        if not hasattr(self.worker, 'checkpoint_manager'):
            raise RuntimeError(f"Checkpoint manager not initialized for worker")

        # Delegate to checkpoint manager which has the actual cleanup logic
        return self.worker.checkpoint_manager.cleanup_local_checkpoints_based_on_step(local_checkpoint_dir, max_step)


    # Training-specific methods
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data) -> "DataProto":
        # Step-GRPO and legacy paths both pass a single flat DataProto
        return self.worker.update_actor(data)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor_with_sft(self, ppo_data: "DataProto", sft_data: "DataProto") -> "DataProto":
        """
        Dual-loop update with both PPO and SFT data.

        Args:
            ppo_data: DataProto for PPO update (agent trajectories)
            sft_data: DataProto for SFT update (expert trajectories)

        Returns:
            DataProto with combined metrics from both updates
        """
        return self.worker.update_actor_with_sft(ppo_data, sft_data)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor_sft_only(self, sft_data: "DataProto") -> "DataProto":
        """
        SFT-only update without PPO (for SFT-only training mode).

        Args:
            sft_data: DataProto for SFT update (expert trajectories)

        Returns:
            DataProto with metrics from SFT update
        """
        return self.worker.update_actor_sft_only(sft_data)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data) -> "DataProto":
        return self.worker.update_critic(data)

    # Shared methods for both rollout and training
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_probs(self, data) -> "DataProto":
        return self.worker.compute_log_probs(data)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_probs(self, data) -> "DataProto":
        return self.worker.compute_ref_log_probs(data)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data) -> "DataProto":
        return self.worker.compute_values(data)
