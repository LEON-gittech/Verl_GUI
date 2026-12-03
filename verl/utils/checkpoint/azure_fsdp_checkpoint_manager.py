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
import re
import time
import logging
from pathlib import Path
from typing import Optional, Union, List
import shutil
import warnings

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType
from transformers import PreTrainedTokenizer, ProcessorMixin

from .checkpoint_manager import BaseCheckpointManager
from .fsdp_checkpoint_manager import FSDPCheckpointManager
from ...communication.azure_storage_backend import AzureStorageBackend

logger = logging.getLogger(__name__)


class AzureFSDPCheckpointManager(BaseCheckpointManager):
    """
    An enhanced FSDP checkpoint manager that supports Azure Storage for multi-node synchronization.
    
    This manager solves the problem where each node can only see its local checkpoint files
    by uploading all checkpoint files to a shared Azure Storage location, allowing the
    entry node (rank 0) to access all checkpoint files from all nodes.
    """
    
    def __init__(
        self,
        model: FSDP,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        processing_class: Union[PreTrainedTokenizer, ProcessorMixin],
        azure_storage_backend: Optional[AzureStorageBackend] = None,
        temp_dir: str = "/tmp/azure_checkpoints",
        actor: Optional = None,  # Optional actor (deprecated, kept for compatibility)
        config: Optional = None,  # Configuration for save_limit and paths
    ):
        super().__init__(model, optimizer, lr_scheduler, processing_class)
        
        # Create composed FSDPCheckpointManager for local checkpoint operations
        self.fsdp_checkpoint_manager = FSDPCheckpointManager(
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            processing_class=processing_class,
            config=config
        )
        
        self.azure_storage_backend = azure_storage_backend
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self._should_merge = False  # Will be set based on rollout_mode
        self.actor = actor  # Deprecated, kept for compatibility
        self.config = config
        
        # Setup local merged checkpoint directory
        self.local_merged_dir = Path(temp_dir) / "local_merged_checkpoints"
        self.local_merged_dir.mkdir(parents=True, exist_ok=True)

        # Get checkpoint retention limit from config.checkpoint.fsdp_max_keep
        self.max_checkpoints_to_keep = getattr(config.checkpoint, 'fsdp_max_keep', 3) if config and hasattr(config, 'checkpoint') else 3

        # Azure FSDP checkpoint cleanup configuration
        # Default: disabled (enable_azure_fsdp_cleanup=False)
        self.enable_azure_fsdp_cleanup = getattr(config.checkpoint, 'enable_azure_fsdp_cleanup', False) if config and hasattr(config, 'checkpoint') else False
        self.azure_fsdp_max_to_keep = getattr(config.checkpoint, 'azure_fsdp_max_to_keep', 3) if config and hasattr(config, 'checkpoint') else 3
        
    def load_checkpoint(self, path: Optional[str] = None):
        """
        Load checkpoint by delegating to the composed FSDPCheckpointManager.
        This ensures we use the exact same loading logic without duplication.
        """
        return self.fsdp_checkpoint_manager.load_checkpoint(path)

    def save_checkpoint(self, *args, **kwargs):
        """Required by BaseCheckpointManager but not used in refactored architecture."""
        pass

    def save_fsdp_checkpoint(self, path: str, save_optimizer: bool = True, max_checkpoints_to_keep: int = 3):
        """
        Save FSDP checkpoint locally ONLY, without any Azure upload.
        This is used for local FSDP checkpoints that may be uploaded later.

        Args:
            path: Local filesystem path for the checkpoint
            save_optimizer: Whether to save optimizer state
            max_checkpoints_to_keep: Number of local checkpoints to retain
        """
        if self.rank == 0:
            logger.info(f"[AzureFSDPCheckpointManager] Saving FSDP checkpoint locally to: {path}")

        # Save locally via the composed FSDPCheckpointManager
        try:
            self.fsdp_checkpoint_manager.save_checkpoint(path, save_optimizer=save_optimizer, max_checkpoints_to_keep=max_checkpoints_to_keep)
        except Exception as e:
            logger.error(f"[Rank {self.rank}] Local FSDP checkpoint save failed: {e}")
            raise RuntimeError(f"Local FSDP checkpoint save failed: {e}")

        # Synchronize after local save
        if dist.is_initialized():
            dist.barrier()
            if self.rank == 0:
                logger.info(f"[AzureFSDPCheckpointManager] FSDP checkpoint save completed")

    def save_merged_checkpoint(self, azure_path: str, save_optimizer: bool = False):
        """
        Merge FSDP checkpoint and save locally ONLY (no upload).
        The merged checkpoint can be uploaded separately via upload_checkpoints().

        Args:
            azure_path: Path identifier for the checkpoint (used to extract step number)
            save_optimizer: Whether to include optimizer state (typically False for rollout)

        Returns:
            str: Path to the local merged checkpoint directory
        """
        if self.rank == 0:
            logger.info(f"[AzureFSDPCheckpointManager] Starting checkpoint merge for: {azure_path}")

        # Synchronize before starting checkpoint operations
        if dist.is_initialized():
            dist.barrier()

        # Perform model merging (local save only, no upload)
        merged_local_path = None
        should_merge = hasattr(self, '_should_merge') and self._should_merge
        if should_merge:
            try:
                # This will merge the model and save locally (rank 0 only)
                merged_local_path = self._merge_checkpoint_locally(azure_path, save_optimizer)
                if self.rank == 0:
                    logger.info(f"[AzureFSDPCheckpointManager] Checkpoint merge completed, saved to: {merged_local_path}")
            except Exception as e:
                logger.error(f"[Rank {self.rank}] Model merging failed: {e}")
                raise RuntimeError(f"Model merging failed: {e}")
        else:
            if self.rank == 0:
                logger.warning(f"[AzureFSDPCheckpointManager] Merge mode not enabled, nothing to do")

        # Final synchronization
        if dist.is_initialized():
            dist.barrier()

        return merged_local_path
    
    def _merge_checkpoint_locally(self, azure_path: str, save_optimizer: bool = False) -> str:
        """
        Handle checkpoint merging using FSDP's built-in full state dict functionality.
        ALL ranks must participate in this function for FSDP state dict collection.
        Only rank 0 will actually save the merged checkpoint.
        """
        try:
            # Import the new FSDP utils function and other dependencies
            from ..fsdp_utils import get_fsdp_full_state_dict
            from accelerate import init_empty_weights
            from transformers import GenerationConfig

            # Use FSDP's built-in functionality to get complete state dict
            # This correctly handles replicated vs sharded parameters automatically
            state_dict = get_fsdp_full_state_dict(
                self.model,
                offload_to_cpu=True,
                rank0_only=True
            )
            
            # Skip verification - removed per user request
            merge_verification = None
            
            if self.rank == 0:
                # Extract step number from azure_path (format: "checkpoint/global_step_N")
                import re
                step_match = re.search(r'global_step_(\d+)', azure_path)
                if not step_match:
                    raise ValueError(f"Could not extract step number from azure_path: {azure_path}")
                step_num = step_match.group(1)
                
                # Create target directory structure directly (no unnecessary temp dir)
                merged_dir_name = f"global_step_{step_num}_merged"
                hf_local_path = Path(self.temp_dir) / merged_dir_name
                if hf_local_path.exists():
                    shutil.rmtree(hf_local_path)
                hf_local_path.mkdir(parents=True, exist_ok=True)
                
                # Get model config (similar to latest verl implementation)
                if hasattr(self.model, '_fsdp_wrapped_module'):
                    unwrap_model = self.model._fsdp_wrapped_module
                else:
                    unwrap_model = self.model
                    
                model_config = unwrap_model.config
                
                # Determine model class based on architecture (same as latest verl)
                if "ForTokenClassification" in model_config.architectures[0]:
                    from transformers import AutoModelForTokenClassification
                    auto_model_cls = AutoModelForTokenClassification
                elif "ForCausalLM" in model_config.architectures[0]:
                    from transformers import AutoModelForCausalLM
                    auto_model_cls = AutoModelForCausalLM
                elif "ForConditionalGeneration" in model_config.architectures[0]:
                    from transformers import AutoModelForVision2Seq
                    auto_model_cls = AutoModelForVision2Seq
                else:
                    raise NotImplementedError(f"Unknown architecture {model_config.architectures}")
                
                # Create empty model for saving (same as latest verl)
                with init_empty_weights():
                    save_model = auto_model_cls.from_config(model_config, torch_dtype=torch.bfloat16)
                save_model.to_empty(device="cpu")
                
                # Directly use generation config from model config
                # This avoids trying to fetch from potentially unavailable remote repositories
                if save_model.can_generate():
                    logger.info(f"[Rank 0] Using generation config from model config when saving HF model")
                    # The save_model already has generation config from the model_config
                    # No need to explicitly set it
                
                # Save model config and processing class
                model_config.save_pretrained(str(hf_local_path))
                self.processing_class.save_pretrained(str(hf_local_path))
                
                # Save model in HuggingFace format (same as latest verl)
                save_model.save_pretrained(str(hf_local_path), state_dict=state_dict)
                logger.info(f"[Rank 0] Saved merged checkpoint in HuggingFace format to {hf_local_path}")

                # Clean up old local merged checkpoints based on max_checkpoints_to_keep
                if self.max_checkpoints_to_keep > 0:
                    self._cleanup_old_local_merged_checkpoints(int(step_num))
                
                # Clean up memory only (not the directory)
                del state_dict
                del save_model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                logger.info(f"[Rank 0] Checkpoint merge completed successfully in HuggingFace format")
                return str(hf_local_path)
            else:
                # Non-rank-0 processes return None
                return None

        except Exception as e:
            logger.error(f"[Rank {self.rank}] Failed to merge checkpoint: {e}")
            raise
    
    def upload_checkpoints(
        self,
        fsdp_local_path: Optional[str] = None,
        merged_local_path: Optional[str] = None,
        azure_base_path: str = None,
        upload_fsdp: bool = False
    ):
        """
        Upload checkpoints to Azure Storage. Can upload FSDP and/or merged checkpoints.
        Uploads are done serially (one after another) to avoid network congestion.

        Args:
            fsdp_local_path: Local path to FSDP checkpoint (if upload_fsdp=True)
            merged_local_path: Local path to merged checkpoint
            azure_base_path: Base Azure path (e.g., "checkpoint/global_step_100")
                            Will append "_merged" for merged, "_sharded" for FSDP
            upload_fsdp: Whether to upload FSDP checkpoint to Azure

        Returns:
            dict: Upload results with keys 'fsdp_uploaded' and 'merged_uploaded'
        """
        if not self.azure_storage_backend:
            logger.warning("No Azure backend configured, skipping upload")
            return {'fsdp_uploaded': False, 'merged_uploaded': False}

        results = {'fsdp_uploaded': False, 'merged_uploaded': False}

        import threading
        import os

        upload_tasks = []
        upload_errors = []
        upload_lock = threading.Lock()

        # Node leader detection: the first rank on each node uploads FSDP shards
        # Prefer Ray-provided local rank; fall back to modulo when absent.
        try:
            local_rank = int(os.environ.get("RAY_LOCAL_RANK", "0"))
        except Exception:
            local_rank = 0
        
        print(f"azure fsdp checkpoint manager local rank: {local_rank}")
        is_node_leader = (local_rank == 0)

        def upload_fsdp_checkpoint():
            """Upload FSDP checkpoint to Azure"""
            try:
                azure_fsdp_path = f"{azure_base_path}_sharded"  # Use _sharded suffix for FSDP
                logger.info(f"[Rank {self.rank}] (node_leader={is_node_leader}) Uploading FSDP checkpoint to {azure_fsdp_path}")
                success = self.azure_storage_backend.upload(
                    local_path=fsdp_local_path,
                    remote_path=azure_fsdp_path,
                    atomic=True
                )
                if success:
                    logger.info(f"[Rank {self.rank}] FSDP checkpoint uploaded to {azure_fsdp_path}")
                    with upload_lock:
                        results['fsdp_uploaded'] = True
                else:
                    error_msg = f"Failed to upload FSDP checkpoint to {azure_fsdp_path}"
                    logger.error(error_msg)
                    with upload_lock:
                        upload_errors.append(error_msg)
            except Exception as e:
                error_msg = f"Exception uploading FSDP checkpoint: {e}"
                logger.error(error_msg)
                with upload_lock:
                    upload_errors.append(error_msg)

        def upload_merged_checkpoint():
            """Upload merged checkpoint to Azure"""
            try:
                azure_merged_path = f"{azure_base_path}_merged"  # Use _merged suffix for consistency
                logger.info(f"[Rank {self.rank}] Uploading merged checkpoint to {azure_merged_path}")
                success = self.azure_storage_backend.upload(
                    local_path=merged_local_path,
                    remote_path=azure_merged_path,
                    atomic=True
                )
                if success:
                    logger.info(f"[Rank {self.rank}] Merged checkpoint uploaded to {azure_merged_path}")
                    with upload_lock:
                        results['merged_uploaded'] = True
                else:
                    error_msg = f"Failed to upload merged checkpoint to {azure_merged_path}"
                    logger.error(error_msg)
                    with upload_lock:
                        upload_errors.append(error_msg)
            except Exception as e:
                error_msg = f"Exception uploading merged checkpoint: {e}"
                logger.error(error_msg)
                with upload_lock:
                    upload_errors.append(error_msg)

        # Prepare upload tasks
        if upload_fsdp and fsdp_local_path and is_node_leader:
            upload_tasks.append(upload_fsdp_checkpoint)

        # Only global rank 0 uploads merged checkpoint
        if merged_local_path and self.rank == 0:
            upload_tasks.append(upload_merged_checkpoint)

        # Execute uploads serially
        if len(upload_tasks) > 0:
            for task in upload_tasks:
                task()

        # Check for errors
        if upload_errors:
            error_summary = "\n".join(upload_errors)
            raise RuntimeError(f"Checkpoint upload failed with errors:\n{error_summary}")

        # Only log from rank 0 or uploading node leaders
        if results['fsdp_uploaded'] or results['merged_uploaded']:
            logger.info(f"[Rank {self.rank}] Upload completed. FSDP: {results['fsdp_uploaded']}, Merged: {results['merged_uploaded']}")

        # Clean up old Azure FSDP checkpoints after successful upload (if enabled)
        # Only rank 0 cleans Azure FSDP, merged checkpoints are kept indefinitely
        if results['fsdp_uploaded'] and self.rank == 0 and self.enable_azure_fsdp_cleanup:
            try:
                # Extract current step from azure_base_path
                import re
                step_match = re.search(r'global_step_(\d+)', azure_base_path)
                if step_match:
                    current_step = int(step_match.group(1))
                    logger.info(f"[Azure FSDP Cleanup] Cleanup enabled, keeping {self.azure_fsdp_max_to_keep} checkpoints")
                    self.cleanup_old_azure_fsdp_checkpoints(azure_base_path, current_step, self.azure_fsdp_max_to_keep)
            except Exception as e:
                logger.warning(f"[Azure FSDP Cleanup] Failed to cleanup old checkpoints: {e}")
                # Don't fail the upload if cleanup fails
        elif results['fsdp_uploaded'] and self.rank == 0 and not self.enable_azure_fsdp_cleanup:
            logger.debug(f"[Azure FSDP Cleanup] Cleanup disabled, skipping Azure FSDP checkpoint cleanup")

        return results

    def cleanup_old_azure_fsdp_checkpoints(self, azure_base_path: str, current_step: int, max_checkpoints_to_keep: int = 3) -> bool:
        """
        Clean up old FSDP checkpoints in Azure storage by listing and deleting oldest ones.
        Only global rank 0 performs this operation.
        Only deletes FSDP sharded checkpoints, not merged checkpoints.

        Args:
            azure_base_path: Base Azure path for current checkpoint (e.g., "exp_001/checkpoint/global_step_100")
            current_step: Current checkpoint step number
            max_checkpoints_to_keep: Number of latest checkpoints to keep

        Returns:
            bool: True if cleanup succeeded or not needed, False otherwise
        """
        # Only global rank 0 performs Azure FSDP cleanup (caller should check)
        if self.rank != 0:
            return True

        if not self.azure_storage_backend:
            return False

        try:
            # Extract checkpoint prefix from azure_base_path
            checkpoint_prefix = '/'.join(azure_base_path.split('/')[:-1])

            # List all FSDP sharded checkpoints in Azure
            all_items = self.azure_storage_backend.list(checkpoint_prefix + "/", "*")

            # Find all FSDP sharded checkpoint directories (pattern: global_step_N_sharded)
            fsdp_checkpoints = {}  # step -> path
            for item in all_items:
                match = re.search(r'global_step_(\d+)_sharded', item)
                if match:
                    step = int(match.group(1))
                    # Store the base path (without file suffix)
                    ckpt_path = f"{checkpoint_prefix}/global_step_{step}_sharded"
                    fsdp_checkpoints[step] = ckpt_path

            # Get unique checkpoint steps sorted
            checkpoint_steps = sorted(fsdp_checkpoints.keys())

            logger.info(f"[Azure FSDP Cleanup] Found {len(checkpoint_steps)} FSDP sharded checkpoints: {checkpoint_steps}")

            # If we have more than max_checkpoints_to_keep, delete the oldest ones
            if len(checkpoint_steps) <= max_checkpoints_to_keep:
                logger.info(f"[Azure FSDP Cleanup] No cleanup needed, have {len(checkpoint_steps)} checkpoints, keeping {max_checkpoints_to_keep}")
                return True

            # Calculate how many to delete
            num_to_delete = len(checkpoint_steps) - max_checkpoints_to_keep
            steps_to_delete = checkpoint_steps[:num_to_delete]  # Delete oldest ones

            logger.info(f"[Azure FSDP Cleanup] Deleting {num_to_delete} old FSDP checkpoints at steps: {steps_to_delete} (keeping latest {max_checkpoints_to_keep})")

            total_deleted = 0
            failed_deletes = []

            for step in steps_to_delete:
                fsdp_checkpoint_path = fsdp_checkpoints[step]
                try:
                    # Check if directory exists
                    if not self.azure_storage_backend.exists(fsdp_checkpoint_path):
                        logger.info(f"[Azure FSDP Cleanup][Rank {self.rank}] FSDP checkpoint directory not found at {fsdp_checkpoint_path}, skipping")
                        continue

                    # Delete entire directory recursively
                    self.azure_storage_backend.delete(fsdp_checkpoint_path)
                    logger.info(f"[Azure FSDP Cleanup][Rank {self.rank}] Deleted Azure FSDP checkpoint: {fsdp_checkpoint_path}")
                    total_deleted += 1

                except Exception as e:
                    logger.warning(f"[Azure FSDP Cleanup][Rank {self.rank}] Failed to delete checkpoint directory {fsdp_checkpoint_path}: {e}")
                    failed_deletes.append(fsdp_checkpoint_path)

            # Log summary
            cleanup_success = len(failed_deletes) == 0
            logger.info(f"[Azure FSDP Cleanup][Rank {self.rank}] Completed Azure cleanup: deleted {total_deleted}/{num_to_delete}, success={cleanup_success}")
            return cleanup_success

        except Exception as e:
            logger.error(f"[Azure FSDP Cleanup][Rank {self.rank}] Error during Azure FSDP checkpoint cleanup: {e}")
            return False

    def _cleanup_old_local_merged_checkpoints(self, current_step: int = None):
        """
        Clean up old local merged checkpoints based on max_checkpoints_to_keep.
        Keep only the most recent max_checkpoints_to_keep checkpoints.
        Only global rank 0 performs this cleanup since only rank 0 creates merged checkpoints.

        Args:
            current_step: Optional current step. If None, uses all found checkpoints.
        """
        if self.max_checkpoints_to_keep <= 0:
            return

        # Only global rank 0 performs cleanup (merged checkpoints only exist on rank 0)
        if self.rank != 0:
            return

        # List all merged checkpoint directories in temp_dir
        merged_pattern = "global_step_*_merged"
        merged_dirs = sorted(self.temp_dir.glob(merged_pattern))

        if not merged_dirs:
            return

        # Extract step numbers and sort
        checkpoint_steps = []
        for dir_path in merged_dirs:
            import re
            match = re.search(r'global_step_(\d+)_merged', dir_path.name)
            if match:
                step = int(match.group(1))
                # If current_step provided, only consider checkpoints before current
                if current_step is None or step < current_step:
                    checkpoint_steps.append((step, dir_path))

        # Sort by step number in descending order (newest first)
        checkpoint_steps.sort(reverse=True, key=lambda x: x[0])

        # If we have more checkpoints than max_keep, remove the oldest ones
        if len(checkpoint_steps) > self.max_checkpoints_to_keep:
            # Keep the newest max_checkpoints_to_keep, remove the rest
            to_remove = checkpoint_steps[self.max_checkpoints_to_keep:]

            logger.info(f"[Rank {self.rank}] Local merged checkpoint cleanup: found {len(checkpoint_steps)} checkpoints, keeping {self.max_checkpoints_to_keep}")

            for step, dir_path in to_remove:
                logger.info(f"[Rank {self.rank}] Removing old local merged checkpoint: {dir_path} (step {step})")
                shutil.rmtree(dir_path, ignore_errors=True)
    
    def set_merge_mode(self, should_merge: bool):
        """
        Set whether this checkpoint manager should perform merging.
        Should be called based on rollout_mode configuration.
        """
        self._should_merge = should_merge
    
    def list_available_checkpoints(self) -> List[int]:
        """
        List all available checkpoints in Azure Storage.
        Returns checkpoint steps (integers) sorted in ascending order.
        
        Business logic: Parse checkpoint naming conventions from directory structure.
        """
        if not self.azure_storage_backend:
            logger.warning("No Azure backend configured, cannot list checkpoints")
            return []
        
        try:
            # List all checkpoint directories in checkpoint path
            checkpoint_path = self.config.storage.get_checkpoint_path() if self.config and hasattr(self.config, 'storage') else "checkpoint/"
            checkpoint_dirs = self.azure_storage_backend.list(checkpoint_path, "*")
            
            checkpoints = set()  # Use set to avoid duplicates
            for checkpoint_path in checkpoint_dirs:
                # Parse checkpoint step from directory path
                step = self._parse_checkpoint_step(checkpoint_path)
                if step is not None:
                    checkpoints.add(step)
                    logger.debug(f"Found checkpoint step {step} from {checkpoint_path}")
            
            # Convert set to sorted list
            unique_steps = sorted(list(checkpoints))
            logger.info(f"Found {len(unique_steps)} available checkpoints: {unique_steps}")
            return unique_steps
            
        except Exception as e:
            logger.error(f"Failed to list available checkpoints: {e}")
            return []
    
    def _parse_checkpoint_step(self, path: str) -> Optional[int]:
        """
        Parse checkpoint step number from file path.
        Handles both global_step_N and global_step_N_merged formats.
        """
        import re
        # Match patterns like global_step_123 or global_step_123_merged
        match = re.search(r'global_step_(\d+)(?:_merged)?', path)
        if match:
            return int(match.group(1))
        return None
    
    def _cleanup_local_checkpoints_after_azure_step(self, checkpoint_dir: str, max_step: int) -> None:
        """
        Delete local FSDP checkpoints with step numbers greater than max_step.
        This should only be called by one rank per node (rank % n_gpu_per_node == 0).
        
        Args:
            checkpoint_dir: Directory containing local FSDP checkpoints
            max_step: Maximum step to keep, delete all checkpoints after this
        """
        checkpoint_path = Path(checkpoint_dir)
        if not checkpoint_path.exists():
            logger.warning(f"[Rank {self.rank}] Checkpoint directory {checkpoint_dir} does not exist")
            return
        
        deleted_checkpoints = []
        
        # Delete FSDP checkpoints that exceed the Azure merged checkpoint step
        for path in checkpoint_path.glob("global_step_*"):
            if path.is_dir():
                try:
                    step = int(path.name.split("_")[-1])
                    if step > max_step:
                        logger.info(f"[Rank {self.rank}] Deleting local FSDP checkpoint at step {step} (exceeds Azure merged step {max_step})")
                        shutil.rmtree(path)
                        deleted_checkpoints.append(step)
                except (ValueError, Exception) as e:
                    logger.warning(f"[Rank {self.rank}] Failed to process/delete checkpoint {path}: {e}")
        
        if deleted_checkpoints:
            logger.info(f"[Rank {self.rank}] Deleted {len(deleted_checkpoints)} local FSDP checkpoints that exceeded Azure merged checkpoint: {deleted_checkpoints}")

    def cleanup_local_checkpoints_based_on_step(self, local_checkpoint_dir: str, max_step: int) -> None:
        """
        Delegate to composed FSDPCheckpointManager for local checkpoint cleanup.
        This is called after entry node determines the safe checkpoint version.

        Args:
            local_checkpoint_dir: Directory containing local FSDP checkpoints
            max_step: Maximum checkpoint step to keep (delete anything higher)
        """
        # Delegate to the composed FSDP checkpoint manager
        return self.fsdp_checkpoint_manager.cleanup_local_checkpoints_based_on_step(local_checkpoint_dir, max_step)

    def _cleanup_old_checkpoints_if_needed(self, max_keep: int = 3):
        """
        Delegate to composed FSDPCheckpointManager for cleanup of old checkpoints.
        This maintains the latest max_keep checkpoints locally.

        Args:
            max_keep: Number of latest checkpoints to keep
        """
        # Delegate to the composed FSDP checkpoint manager
        return self.fsdp_checkpoint_manager._cleanup_old_checkpoints_if_needed(max_keep)
