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

import os
import shutil
import warnings
import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType
from transformers import PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

from .checkpoint_manager import BaseCheckpointManager


class FSDPCheckpointManager(BaseCheckpointManager):
    """
    A checkpoint manager that saves and loads
    - model
    - optimizer
    - lr_scheduler
    - extra_states
    in a SPMD way.

    We save
    - sharded model states and optimizer states
    - full lr_scheduler states
    - huggingface tokenizer and config for ckpt merge
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        processing_class: Union[PreTrainedTokenizer, ProcessorMixin],
        config=None,  # Add optional config parameter
    ):
        super().__init__(model, optimizer, lr_scheduler, processing_class)
        self.config = config  # Store config for path resolution

    def load_checkpoint(self, path: Optional[str] = None):
        if path is None:
            return

        # ASSERTION: Ensure all nodes are loading checkpoints, not just entry node
        import os
        hostname = os.environ.get('HOSTNAME', 'unknown')
        node_rank = os.environ.get('NODE_RANK', '0')
        print(f"[Node-{hostname}][NodeRank-{node_rank}][Rank-{self.rank}] Loading checkpoint from {path}")

        # every rank download its own checkpoint

        model_path = os.path.join(path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
        optim_path = os.path.join(path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
        extra_state_path = os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")
        print(f"[rank-{self.rank}]: Loading from {model_path} and {optim_path} and {extra_state_path}.")
        model_state_dict = torch.load(model_path, weights_only=False)
        optimizer_state_dict = torch.load(optim_path, weights_only=False)
        extra_state_dict = torch.load(extra_state_path, weights_only=False)
        lr_scheduler_state_dict = extra_state_dict["lr_scheduler"]

        # Check config for offload settings
        # The rollout cluster doesn't have role-specific config, so check multiple paths
        offload_to_cpu = False
        if self.config:
            # Check actor config (most common for rollout)
            if hasattr(self.config, 'actor') and hasattr(self.config.actor, 'offload'):
                offload_to_cpu = self.config.actor.offload.offload_params
            # Also check critic and ref configs
            elif hasattr(self.config, 'critic') and hasattr(self.config.critic, 'offload'):
                offload_to_cpu = self.config.critic.offload.offload_params
            elif hasattr(self.config, 'ref') and hasattr(self.config.ref, 'offload'):
                offload_to_cpu = self.config.ref.offload.offload_params
        
        # Log the offload decision for debugging
        print(f"[FSDPCheckpointManager] load_checkpoint: offload_to_cpu={offload_to_cpu} (rank={self.rank})")
        
        # CRITICAL: Assert that offload_to_cpu is False when using GPU Memory Management
        # This ensures parameters stay on GPU for proper FSDP operations
        assert offload_to_cpu is False, (
            f"offload_to_cpu must be False for GPU Memory Management, but got {offload_to_cpu}. "
            f"Please set worker.{{actor,critic,ref}}.offload.offload_params=false in config"
        )
        
        state_dict_config = ShardedStateDictConfig(offload_to_cpu=offload_to_cpu)
        optim_config = ShardedOptimStateDictConfig(offload_to_cpu=offload_to_cpu)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FSDP.state_dict_type(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_config, optim_config):
                self.model.load_state_dict(model_state_dict)
                if self.optimizer is not None:
                    self.optimizer.load_state_dict(optimizer_state_dict)

        if self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)

        # recover random state
        if "rng" in extra_state_dict:
            self.load_rng_state(extra_state_dict["rng"])

    def save_checkpoint(self, path: str, save_optimizer: bool = True, max_checkpoints_to_keep: int = 3):
        if self.rank == 0:
            logging.info(f"[FSDPCheckpointManager] Saving checkpoint to {path}")

        path = self.local_mkdir(path)
        dist.barrier()

        # Cleanup old checkpoints - only on the first GPU of each node
        self._cleanup_old_checkpoints_if_needed(max_checkpoints_to_keep)

        # every rank will save its own model and optim shard
        # Check config for offload settings
        # The rollout cluster doesn't have role-specific config, so check multiple paths
        offload_to_cpu = False
        if self.config:
            # Check actor config (most common for rollout)
            if hasattr(self.config, 'actor') and hasattr(self.config.actor, 'offload'):
                offload_to_cpu = self.config.actor.offload.offload_params
            # Also check critic and ref configs
            elif hasattr(self.config, 'critic') and hasattr(self.config.critic, 'offload'):
                offload_to_cpu = self.config.critic.offload.offload_params
            elif hasattr(self.config, 'ref') and hasattr(self.config.ref, 'offload'):
                offload_to_cpu = self.config.ref.offload.offload_params
        
        # Log the offload decision for debugging (rank 0 only)
        if self.rank == 0:
            logging.debug(f"[FSDPCheckpointManager] save_checkpoint: offload_to_cpu={offload_to_cpu}")
        
        # CRITICAL: Assert that offload_to_cpu is False when using GPU Memory Management
        # This ensures parameters stay on GPU for proper FSDP operations
        assert offload_to_cpu is False, (
            f"offload_to_cpu must be False for GPU Memory Management, but got {offload_to_cpu}. "
            f"Please set worker.{{actor,critic,ref}}.offload.offload_params=false in config"
        )
        
        state_dict_config = ShardedStateDictConfig(offload_to_cpu=offload_to_cpu)
        optim_config = ShardedOptimStateDictConfig(offload_to_cpu=offload_to_cpu)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with FSDP.state_dict_type(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_config, optim_config):
                model_state_dict = self.model.state_dict()
                if self.optimizer is not None and save_optimizer:
                    optimizer_state_dict = self.optimizer.state_dict()
                else:
                    optimizer_state_dict = None

                if self.lr_scheduler is not None:
                    lr_scheduler_state_dict = self.lr_scheduler.state_dict()
                else:
                    lr_scheduler_state_dict = None

                extra_state_dict = {
                    "lr_scheduler": lr_scheduler_state_dict,
                    "rng": self.get_rng_state(),
                }
                model_path = os.path.join(path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                optim_path = os.path.join(path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                extra_path = os.path.join(path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

                # Only log from rank 0 to reduce verbosity
                if self.rank == 0:
                    logging.debug(f"[FSDPCheckpointManager] Saving FSDP shards, optimizer, and extra_state")
                torch.save(model_state_dict, model_path)
                if self.optimizer is not None and save_optimizer:
                    torch.save(optimizer_state_dict, optim_path)

                torch.save(extra_state_dict, extra_path)

        # wait for everyone to dump to local
        dist.barrier()

        if self.rank == 0:
            # Save HuggingFace config directly to checkpoint path (no huggingface subdirectory)
            os.makedirs(path, exist_ok=True)
            assert isinstance(self.model._fsdp_wrapped_module, PreTrainedModel)
            self.model._fsdp_wrapped_module.config.save_pretrained(path)
            self.model._fsdp_wrapped_module.generation_config.save_pretrained(path)
            self.processing_class.save_pretrained(path)

        dist.barrier()
    
    def get_local_checkpoint_dir(self) -> Path:
        """Get local checkpoint directory from config or default"""
        # Default to /mnt/local_fsdp_checkpoints if not configured
        # Check multiple possible config locations
        base_dir = None
        
        # Try different config attribute paths
        if hasattr(self, 'config'):
            if hasattr(self.config, 'checkpoint') and hasattr(self.config.checkpoint, 'fsdp_recovery_dir'):
                base_dir = self.config.checkpoint.fsdp_recovery_dir
            elif hasattr(self.config, 'fsdp_recovery_dir'):
                base_dir = self.config.fsdp_recovery_dir
            # Backward compatibility with old name
            elif hasattr(self.config, 'checkpoint') and hasattr(self.config.checkpoint, 'local_checkpoint_dir'):
                base_dir = self.config.checkpoint.local_checkpoint_dir
        
        # Use default if not found (use /mnt for persistent storage)
        if base_dir is None:
            base_dir = '/mnt/local_fsdp_checkpoints'
        
        return Path(base_dir)
    
    def list_local_checkpoints(self) -> List[int]:
        """List all local FSDP checkpoints and return step numbers"""
        checkpoint_dir = self.get_local_checkpoint_dir()
        if not checkpoint_dir.exists():
            return []
        
        steps = []
        for path in checkpoint_dir.glob("global_step_*"):
            # Check if it's a valid checkpoint with SUCCESS marker
            if path.is_dir() and (path / "SUCCESS").exists():
                try:
                    step = int(path.name.split("_")[-1])
                    steps.append(step)
                except ValueError:
                    continue
        return sorted(steps)
    
    def get_latest_local_checkpoint_step(self) -> Optional[int]:
        """Get the latest local checkpoint step number"""
        steps = self.list_local_checkpoints()
        return steps[-1] if steps else None
    
    def _cleanup_old_checkpoints_if_needed(self, max_keep: int = 3):
        """
        Cleanup old local FSDP checkpoints, keeping only the latest max_keep.
        Only runs on the first GPU of each node (rank % gpu_per_node == 0).

        Args:
            max_keep: Number of latest checkpoints to keep
        """
        # ASSERTION: Log which node is participating to verify multi-node execution
        import os
        hostname = os.environ.get('HOSTNAME', 'unknown')
        node_rank = os.environ.get('NODE_RANK', '0')

        # CRITICAL: Cannot use torch.cuda.device_count() because CUDA_VISIBLE_DEVICES is set per process
        # Must get actual GPUs per node from config or environment
        gpu_per_node = int(os.environ.get('LOCAL_WORLD_SIZE', '8'))

        # Fallback: Try to get from config if available
        if hasattr(self, 'config') and self.config:
            if hasattr(self.config, 'trainer') and hasattr(self.config.trainer, 'n_gpus_per_node'):
                gpu_per_node = self.config.trainer.n_gpus_per_node

        should_cleanup = (self.rank % gpu_per_node == 0)

        if not should_cleanup:
            return
        
        try:
            checkpoint_dir = self.get_local_checkpoint_dir()

            if not checkpoint_dir.exists():
                return

            # List all checkpoint directories (including incomplete ones for cleanup)
            checkpoints = []
            for path in checkpoint_dir.glob("global_step_*"):
                if path.is_dir():
                    try:
                        step = int(path.name.split("_")[-1])
                        checkpoints.append((step, path))
                    except ValueError:
                        continue

            if len(checkpoints) <= max_keep:
                return

            # Sort by step and identify checkpoints to remove
            checkpoints.sort(key=lambda x: x[0])
            to_remove = checkpoints[:-max_keep]
            to_keep = checkpoints[-max_keep:]

            # Remove old checkpoints
            removed_steps = []
            for step, path in to_remove:
                try:
                    shutil.rmtree(path, ignore_errors=True)
                    removed_steps.append(step)
                except Exception as e:
                    logging.warning(f"[FSDPCheckpointManager-Rank-{self.rank}] Could not remove checkpoint step {step}: {e}")

            # Only log summary from rank 0
            if self.rank == 0 and removed_steps:
                kept_steps = [step for step, _ in to_keep]
                logging.info(f"[FSDPCheckpointManager] Cleaned up {len(removed_steps)} old checkpoints (removed: {removed_steps}, kept: {kept_steps})")

        except Exception as e:
            node_id = os.environ.get('HOSTNAME', 'unknown')
            logging.error(f"[Local FSDP Cleanup][Node-{node_id}-Rank-{self.rank}] Failed to cleanup checkpoints: {e}")

    def cleanup_local_checkpoints_based_on_step(self, local_checkpoint_dir: str, max_step: int) -> None:
        """
        Cleanup local FSDP checkpoints that exceed a specific step.
        Called after entry node determines the safe checkpoint version.
        Only one rank per node performs the actual cleanup.

        Args:
            local_checkpoint_dir: Directory containing local FSDP checkpoints
            max_step: Maximum checkpoint step to keep (delete anything higher)
        """
        # Log participation from all nodes
        hostname = os.environ.get('HOSTNAME', 'unknown')
        node_rank = os.environ.get('NODE_RANK', '0')

        # CRITICAL: Cannot use torch.cuda.device_count() because CUDA_VISIBLE_DEVICES is set per process
        # Must get actual GPUs per node from config or environment
        gpu_per_node = int(os.environ.get('LOCAL_WORLD_SIZE', '8'))

        # Fallback: Try to get from config if available
        if hasattr(self, 'config') and self.config:
            if hasattr(self.config, 'trainer') and hasattr(self.config.trainer, 'n_gpus_per_node'):
                gpu_per_node = self.config.trainer.n_gpus_per_node

        # Only one rank per node should perform cleanup
        should_cleanup = (self.rank % gpu_per_node == 0)

        if not should_cleanup:
            return

        # Perform cleanup of checkpoints > max_step
        checkpoint_path = Path(local_checkpoint_dir)
        if not checkpoint_path.exists():
            logging.info(f"[Rank-{self.rank}] Checkpoint directory {local_checkpoint_dir} does not exist")
            return

        deleted_checkpoints = []
        for path in checkpoint_path.glob("global_step_*"):
            if path.is_dir():
                try:
                    step = int(path.name.split("_")[-1])
                    if step > max_step:
                        logging.info(f"[Node-{hostname}][Rank-{self.rank}] Deleting local FSDP checkpoint at step {step} (exceeds broadcasted step {max_step})")
                        shutil.rmtree(path)
                        deleted_checkpoints.append(step)
                except (ValueError, Exception) as e:
                    logging.warning(f"[Rank-{self.rank}] Failed to process/delete checkpoint {path}: {e}")

        if deleted_checkpoints:
            logging.info(f"[Node-{hostname}][Rank-{self.rank}] Deleted {len(deleted_checkpoints)} local checkpoints: {deleted_checkpoints}")
        else:
            logging.info(f"[Node-{hostname}][Rank-{self.rank}] No checkpoints to delete (all <= step {max_step})")


def cleanup_all_local_fsdp_checkpoints(fsdp_recovery_dir: str) -> dict:
    """
    Clean all local FSDP checkpoints from the specified directory.
    This function is designed to be called via Ray remote on each training node.

    Args:
        fsdp_recovery_dir: Directory containing local FSDP checkpoints

    Returns:
        dict: Result containing:
            - success: bool - Whether cleanup succeeded
            - cleaned_count: int - Number of checkpoints removed
            - error: str - Error message if failed (None if successful)
    """
    import os
    from pathlib import Path

    hostname = os.environ.get('HOSTNAME', 'unknown')
    node_rank = os.environ.get('NODE_RANK', '0')

    try:
        checkpoint_path = Path(fsdp_recovery_dir)

        if not checkpoint_path.exists():
            logging.info(f"[Node-{hostname}][NodeRank-{node_rank}] Checkpoint directory {fsdp_recovery_dir} does not exist, nothing to clean")
            return {
                "success": True,
                "cleaned_count": 0,
                "error": None,
                "node": hostname
            }

        # Find all checkpoint directories
        checkpoints = []
        for path in checkpoint_path.glob("global_step_*"):
            if path.is_dir():
                try:
                    step = int(path.name.split("_")[-1])
                    checkpoints.append((step, path))
                except ValueError:
                    # Not a valid checkpoint directory name, skip
                    continue

        if not checkpoints:
            logging.info(f"[Node-{hostname}][NodeRank-{node_rank}] No checkpoints found in {fsdp_recovery_dir}")
            return {
                "success": True,
                "cleaned_count": 0,
                "error": None,
                "node": hostname
            }

        # Remove all checkpoints
        removed_steps = []
        for step, path in checkpoints:
            try:
                shutil.rmtree(path, ignore_errors=True)
                removed_steps.append(step)
                logging.info(f"[Node-{hostname}][NodeRank-{node_rank}] Removed checkpoint at step {step}")
            except Exception as e:
                logging.warning(f"[Node-{hostname}][NodeRank-{node_rank}] Failed to remove checkpoint step {step}: {e}")

        logging.info(f"[Node-{hostname}][NodeRank-{node_rank}] Cleanup complete: removed {len(removed_steps)} checkpoints from {fsdp_recovery_dir}")

        return {
            "success": True,
            "cleaned_count": len(removed_steps),
            "removed_steps": removed_steps,
            "error": None,
            "node": hostname
        }

    except Exception as e:
        error_msg = f"[Node-{hostname}][NodeRank-{node_rank}] Failed to cleanup checkpoints: {str(e)}"
        logging.error(error_msg)
        return {
            "success": False,
            "cleaned_count": 0,
            "error": str(e),
            "node": hostname
        }

