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
Unified checkpoint management for Verl-GUI rollout cluster.

This module consolidates all checkpoint-related logic previously scattered
across RolloutTaskManager, providing a clean interface for checkpoint
detection, loading, and cleanup operations.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional
import re

import ray

from verl.communication.storage import Storage
from verl.communication.distributed_checkpoint_downloader import CheckpointDownloader
from verl.single_controller.base.worker_group import WorkerGroup


class CheckpointManager:
    """
    Unified checkpoint management for Verl-GUI rollout cluster.
    
    Consolidates all checkpoint-related logic from RolloutTaskManager,
    supporting both FSDP and merged checkpoint architectures.
    """
    
    def __init__(
        self,
        config,
        storage: Storage,
        worker_group: Optional[WorkerGroup] = None,
        distributed_downloaders: Optional[list] = None
    ):
        """
        Initialize CheckpointManager.
        
        Args:
            config: PPOConfig with architecture and storage settings
            storage: Unified storage interface (contains backend)
            worker_group: Worker group for loading checkpoints
            distributed_downloaders: Pre-created distributed downloaders (for parallel init)
        """
        self.config = config
        self.storage = storage
        self.worker_group = worker_group
        
        # State tracking
        self.last_loaded_checkpoint_step = None
        self._no_checkpoint_log_counter = 0  # Counter for reducing log frequency
        
        # Architecture configuration
        self.backend_type = config.storage.backend
        self.is_azure = (self.backend_type == "azure")
        
        # Distributed downloaders for Azure backend
        if distributed_downloaders is not None:
            # Use pre-created downloaders (from parallel init)
            self.downloaders = distributed_downloaders
            
            # Critical assertion: empty list means Ray cluster wasn't ready during init
            if self.is_azure and isinstance(distributed_downloaders, list) and len(distributed_downloaders) == 0:
                raise RuntimeError(
                    "CRITICAL ERROR: CheckpointManager received empty distributed_downloaders list [] for Azure backend!\n"
                    "This means Ray cluster's checkpoint_downloader resources were not detected during "
                    "InitializationCoordinator setup.\n"
                    "Possible causes:\n"
                    "1. Ray cluster nodes not fully started when rollout cluster began\n"
                    "2. Missing --resources='{\"checkpoint_downloader\": 1}' in ray start command\n"
                    "3. Race condition between Ray resource registration and rollout cluster init\n"
                    "\nSolution: Ensure Ray cluster is fully started with checkpoint_downloader resources "
                    "BEFORE launching the rollout cluster."
                )
            
            logging.info(f"Using {len(self.downloaders)} pre-created distributed downloaders")
        else:
            print("distributed downloader is None when initializing the checkpoint manager")
            # Create new downloaders (legacy path)
            self.downloaders = []
            if self.is_azure:
                self._init_distributed_downloaders()
        
        logging.info(
            f"CheckpointManager initialized: "
            f"backend={config.storage.backend}"
        )
    
    # ===================================================================
    # Public Interface
    # ===================================================================
    
    def discover_and_download_latest_checkpoint(self) -> Optional[int]:
        """
        Discover and download latest checkpoint if available.
        
        This method handles the I/O-bound operations (discovery and downloading)
        that can be run in parallel with other initialization tasks.
        
        Returns:
            Optional[int]: Checkpoint step number if downloaded, None if none available/needed
        """
        # Skip checkpoint operations in debug mode
        if hasattr(self.config, 'task_manager') and hasattr(self.config.task_manager, 'debug') and self.config.task_manager.debug:
            logging.info("Debug mode: Skipping checkpoint discovery and download")
            return None
        
        try:
            # Get latest available checkpoint
            new_checkpoint_step = self.get_latest_checkpoint_step()
            
            if not new_checkpoint_step:
                # Only log "No checkpoints available" once every 10 attempts
                self._no_checkpoint_log_counter += 1
                if self._no_checkpoint_log_counter % 10 == 1:
                    logging.info("No checkpoints available")
                return None  # No checkpoint available
            
            # Debug logging to understand checkpoint state
            logging.debug(f"Checkpoint discovery: latest={new_checkpoint_step}, current={self.last_loaded_checkpoint_step}")
            
            if new_checkpoint_step == self.last_loaded_checkpoint_step:
                # Also reduce frequency of "Already have latest checkpoint" logs
                self._no_checkpoint_log_counter += 1
                if self._no_checkpoint_log_counter % 10 == 1:
                    logging.info(f"Already have latest checkpoint: {new_checkpoint_step}")
                return None  # Already have this checkpoint
            
            # Check if checkpoint is ready, wait if still uploading (Azure only)
            if self.is_azure:
                checkpoint_name = self._get_checkpoint_name(new_checkpoint_step)
                checkpoint_path = self.config.storage.get_checkpoint_path(checkpoint_name)
                
                if not self.storage.backend.is_directory_ready(checkpoint_path):
                    logging.info(f"Checkpoint {checkpoint_name} still uploading, waiting for completion...")
                    
                    # Use Azure backend's built-in wait method
                    ready = self.storage.backend.wait_for_directory_ready(
                        checkpoint_path, 
                        timeout=300,  # 5 minutes
                        poll_interval=5
                    )
                    
                    if not ready:
                        logging.error(f"Timeout waiting for checkpoint {checkpoint_name} to be ready after 300s")
                        return None
                    
                    logging.info(f"Checkpoint {checkpoint_name} is now ready")
            else:
                # For filesystem backend, just check if ready
                if not self._is_checkpoint_ready(new_checkpoint_step):
                    logging.debug(f"Checkpoint global_step_{new_checkpoint_step} not ready yet")
                    return None
            
            # Reset counter when a new checkpoint is found
            self._no_checkpoint_log_counter = 0
            logging.info(f"New checkpoint detected: global_step_{new_checkpoint_step} (current loaded: {self.last_loaded_checkpoint_step})")
            
            # Download checkpoint (I/O operation)
            logging.info(f"DEBUG: Checkpoint download check - is_azure={self.is_azure}, num_downloaders={len(self.downloaders) if self.downloaders else 0}")
            if self.is_azure and self.downloaders:
                checkpoint_name = self._get_checkpoint_name(new_checkpoint_step)
                logging.info(f"Downloading {checkpoint_name} to all nodes...")
                if not self._download_to_all_nodes(checkpoint_name):
                    logging.error(f"Failed to download checkpoint {checkpoint_name}")
                    return None
                logging.info(f"Successfully downloaded checkpoint {checkpoint_name}")
            elif self.is_azure and not self.downloaders:
                logging.warning(f"Azure backend but no distributed downloaders available! Cannot download checkpoint global_step_{new_checkpoint_step}")
            else:
                logging.info(f"Non-Azure backend, skipping distributed download for checkpoint global_step_{new_checkpoint_step}")
            
            return new_checkpoint_step
            
        except Exception as e:
            logging.error(f"Error discovering/downloading checkpoint: {e}")
            return None
    
    def load_checkpoint_into_workers(self, checkpoint_step: int) -> bool:
        """
        Load downloaded checkpoint into vLLM workers.
        
        This method handles the GPU-bound operation that requires vLLM workers
        to be fully initialized.
        
        Args:
            checkpoint_step: Step number of checkpoint to load
            
        Returns:
            bool: True if loaded successfully
        """
        # Skip checkpoint loading in debug mode
        if hasattr(self.config, 'task_manager') and hasattr(self.config.task_manager, 'debug') and self.config.task_manager.debug:
            logging.info("Debug mode: Skipping checkpoint loading into workers")
            return True  # Return True to indicate "success" in debug mode
        
        try:
            if not self.worker_group:
                logging.error("Worker group not initialized for checkpoint loading")
                return False
            
            checkpoint_name = self._get_checkpoint_name(checkpoint_step)
            
            # Determine checkpoint path
            if self.is_azure:
                azure_temp_dir = getattr(self.config.storage.azure, "temp_dir", "/tmp/azure_checkpoints")
                checkpoint_path = str(Path(azure_temp_dir) / checkpoint_name)
            else:
                checkpoint_path = Path(self.config.storage.filesystem.path) / self.config.storage.get_checkpoint_path(checkpoint_name)
                if not checkpoint_path.exists():
                    logging.error(f"Checkpoint not found: {checkpoint_path}")
                    return False
                checkpoint_path = str(checkpoint_path)
            
            # Load checkpoint into workers
            logging.info(f"Loading checkpoint into workers from {checkpoint_path}")
            start_time = time.time()
            
            self.worker_group.execute_all_sync(method_name="load_checkpoint", checkpoint_path=checkpoint_path)
            
            load_time = time.time() - start_time
            logging.info(f"Checkpoint {checkpoint_name} loaded into workers in {load_time:.3f}s")
            
            # Update state
            self.last_loaded_checkpoint_step = checkpoint_step

            # Azure optimization: cleanup temp_dir after successful load (non-debug mode only)
            if self.is_azure and self.downloaders:
                # Only cleanup in non-debug mode
                if not (hasattr(self.config, 'task_manager') and
                       hasattr(self.config.task_manager, 'debug') and
                       self.config.task_manager.debug):
                    self._cleanup_downloaded_checkpoint_immediately()

            return True

        except Exception as e:
            logging.error(f"Failed to load checkpoint into workers: {e}")
            return False
    
    def check_and_load_new_checkpoint(self) -> bool:
        """
        Legacy method - discover, download, and load checkpoint in sequence.
        
        This method maintains backward compatibility for the existing polling loop.
        
        Returns:
            bool: True if new checkpoint was loaded, False otherwise
        """
        # Skip all checkpoint operations in debug mode
        if hasattr(self.config, 'task_manager') and hasattr(self.config.task_manager, 'debug') and self.config.task_manager.debug:
            logging.info("Debug mode: Skipping checkpoint check and load")
            return False
        
        try:
            # Phase 1: Discover and download
            checkpoint_step = self.discover_and_download_latest_checkpoint()
            
            if not checkpoint_step:
                return False  # No new checkpoint available
            
            # Phase 2: Load into workers
            success = self.load_checkpoint_into_workers(checkpoint_step)
            
            if success:
                logging.info(f"Successfully loaded checkpoint global_step_{checkpoint_step}")
            else:
                logging.error(f"Failed to load checkpoint global_step_{checkpoint_step}")
            
            return success
            
        except Exception as e:
            logging.error(f"Error checking for new checkpoints: {e}")
            return False
    
    def get_latest_checkpoint_step(self) -> Optional[int]:
        """
        Get the latest available checkpoint step from storage.
        
        Returns:
            Optional[int]: Latest checkpoint step number, or None if no checkpoints
        """
        available_checkpoints = self.list_available_checkpoints()
        if not available_checkpoints:
            return None
        return max(available_checkpoints)
    
    def list_available_checkpoints(self) -> List[int]:
        """
        List all available merged checkpoint steps in storage.

        Returns all merged checkpoint step numbers found without readiness filtering.
        Readiness check for the latest checkpoint is performed separately in
        discover_and_download_latest_checkpoint() which waits for completion if needed.

        Returns:
            List[int]: Sorted list of checkpoint step numbers from merged checkpoints
        """
        try:
            # Use appropriate backend for listing
            if self.is_azure:
                # Direct Azure listing for better performance
                checkpoint_files = self.storage.backend.list(self.config.storage.get_checkpoint_path() + "/", "*")
            else:
                # Use unified storage interface
                checkpoint_files = self.storage.list(self.config.storage.get_checkpoint_path(), "*")

            # Parse unique checkpoint steps - ONLY from merged checkpoints
            checkpoints = set()
            for file_path in checkpoint_files:
                # Only consider merged checkpoints (ignore FSDP sharded)
                if "_merged" in file_path:
                    step = self._parse_checkpoint_step(file_path)
                    if step is not None:
                        checkpoints.add(step)

            # Return all merged checkpoint steps WITHOUT readiness filtering
            # Readiness will be checked for latest checkpoint only in discover_and_download_latest_checkpoint()
            return sorted(list(checkpoints))

        except Exception as e:
            logging.error(f"Failed to list available checkpoints: {e}")
            return []
    
    def cleanup_old_checkpoints(self, max_checkpoints_to_keep: int = None):
        """
        Azure-optimized checkpoint cleanup strategy
        - Azure backend: Skip cleanup, utilize unlimited storage space  
        - Filesystem backend: Keep original max_checkpoints limit
        
        Args:
            max_checkpoints_to_keep: Number of latest checkpoints to keep.
                                    If None, uses config value or defaults to 3.
        """
        # Azure backend optimization: Skip checkpoint quantity limit
        if self.config.storage.backend == "azure":
            logging.info(
                "Azure backend optimization: Skipping checkpoint cleanup. "
                "Azure storage provides unlimited space - keeping all checkpoints for full training history."
            )
            return
        
        # Filesystem backend: Keep original logic unchanged
        if max_checkpoints_to_keep is None:
            max_checkpoints_to_keep = getattr(self.config.storage, 'max_checkpoints_to_keep', 3)
        
        available = self.list_available_checkpoints()
        
        if len(available) <= max_checkpoints_to_keep:
            logging.info(f"Filesystem: No cleanup needed. Found {len(available)} checkpoints, keeping {max_checkpoints_to_keep}")
            return
        
        # Sort in ascending order (oldest first)
        available.sort()
        to_remove = available[:-max_checkpoints_to_keep]  # All but the last N
        
        logging.info(f"Filesystem: Cleaning up {len(to_remove)} old checkpoints")
        
        for step in to_remove:
            try:
                # Remove both regular and merged versions if they exist
                for suffix in ["", "_merged"]:
                    checkpoint_path = self.config.storage.get_checkpoint_path(f"global_step_{step}{suffix}")
                    if self.storage.exists(checkpoint_path):
                        self.storage.delete(checkpoint_path)
                        logging.info(f"Filesystem: Deleted checkpoint: {checkpoint_path}")
            except Exception as e:
                logging.warning(f"Failed to delete checkpoint global_step_{step}: {e}")
        
        # Also trigger cleanup on distributed nodes if applicable
        if self.downloaders:
            self._cleanup_nodes(max_checkpoints_to_keep)
    
    # ===================================================================
    # Internal Methods - Checkpoint Detection
    # ===================================================================
    
    def _parse_checkpoint_step(self, path: str) -> Optional[int]:
        """
        Extract checkpoint step number from file path.
        
        Handles formats:
        - checkpoint/global_step_123/...
        - checkpoint/global_step_123_merged/...
        
        Args:
            path: File or directory path
            
        Returns:
            Optional[int]: Extracted step number, or None if not a checkpoint path
        """
        match = re.search(r'global_step_(\d+)(?:_merged)?', path)
        return int(match.group(1)) if match else None
    
    def _get_checkpoint_name(self, step: int) -> str:
        """
        Get checkpoint directory name.
        
        Args:
            step: Checkpoint step number
            
        Returns:
            str: Checkpoint directory name
        """
        return f"global_step_{step}_merged"
    
    def _is_checkpoint_ready(self, step: int) -> bool:
        """
        Check if checkpoint is ready for loading (upload completed, no .UPLOADING marker).
        
        Args:
            step: Checkpoint step number
            
        Returns:
            bool: True if checkpoint is ready and fully uploaded
        """
        checkpoint_name = self._get_checkpoint_name(step)

        # checkpoint_name already includes _merged suffix
        checkpoint_path = self.config.storage.get_checkpoint_path(checkpoint_name)
        
        try:
            # For Azure, check if upload is complete (no .UPLOADING marker)
            if self.is_azure:
                # Use the backend's is_directory_ready method which checks for .UPLOADING marker
                is_ready = self.storage.backend.is_directory_ready(checkpoint_path)
                if not is_ready:
                    logging.debug(f"Checkpoint {checkpoint_name} still uploading (.UPLOADING marker present)")
                return is_ready
            else:
                # For filesystem, just check if files exist
                files = self.storage.list(checkpoint_path, "*")
                return len(files) > 0
            
        except Exception as e:
            logging.debug(f"Failed to check checkpoint ready status: {e}")
            return False
    
    # ===================================================================
    # Internal Methods - Checkpoint Loading
    # ===================================================================
    
    
    
    # ===================================================================
    # Internal Methods - Distributed Downloading
    # ===================================================================
    
    def _init_distributed_downloaders(self):
        """Initialize Ray actors for distributed checkpoint downloading."""
        try:
            num_nodes = self._get_gpu_node_count()
            if num_nodes > 0:
                self.downloaders: List[CheckpointDownloader]= [
                    CheckpointDownloader.options(
                        resources={"checkpoint_downloader": 1}
                    ).remote(self.config)
                    for _ in range(num_nodes)
                ]
                logging.info(f"Initialized {len(self.downloaders)} distributed checkpoint downloaders")
            else:
                logging.warning("No GPU nodes with checkpoint_downloader resource found")
        except Exception as e:
            logging.warning(f"Failed to initialize distributed downloaders: {e}")
            self.downloaders = []
    
    def _get_gpu_node_count(self) -> int:
        """Get number of GPU nodes with checkpoint_downloader resource."""
        try:
            nodes = ray.nodes()
            gpu_nodes = [
                n for n in nodes 
                if n.get("Resources", {}).get("checkpoint_downloader", 0) > 0
            ]
            return len(gpu_nodes)
        except Exception as e:
            logging.warning(f"Failed to get GPU node count: {e}")
            return 0
    
    def _check_all_nodes_ready(self, checkpoint_name: str) -> bool:
        """Check if all nodes have the checkpoint ready locally."""
        if not self.downloaders:
            return True  # No distributed downloading needed
        
        try:
            check_futures = [
                d.check_local_checkpoint_exists.remote(checkpoint_name)
                for d in self.downloaders
            ]
            results = ray.get(check_futures, timeout=30)
            all_ready = all(results)
            
            if all_ready:
                logging.debug(f"All {len(results)} nodes have checkpoint {checkpoint_name}")
            else:
                ready_count = sum(results)
                logging.debug(f"Only {ready_count}/{len(results)} nodes have checkpoint {checkpoint_name}")
            
            return all_ready
        except Exception as e:
            logging.warning(f"Failed to check node readiness: {e}")
            return False
    
    def _download_to_all_nodes(self, checkpoint_name: str) -> bool:
        """Download checkpoint to all GPU nodes."""
        try:
            download_futures = [
                d.download_merged_checkpoint.remote(checkpoint_name)
                for d in self.downloaders
            ]
            results = ray.get(download_futures, timeout=600)  # 10min timeout
            logging.info(f"Downloaded {checkpoint_name} to {len(results)} nodes")
            return True
        except Exception as e:
            logging.error(f"Failed to download checkpoint to all nodes: {e}")
            return False
    
    def _cleanup_nodes(self, max_checkpoints_to_keep: int):
        """Trigger checkpoint cleanup on all nodes."""
        if not self.downloaders:
            return

        try:
            cleanup_futures = [
                d.cleanup_old_checkpoints.remote(max_checkpoints_to_keep)
                for d in self.downloaders
            ]
            ray.get(cleanup_futures, timeout=60)
            logging.info("Triggered checkpoint cleanup on all nodes")
        except Exception as e:
            logging.warning(f"Failed to cleanup checkpoints on nodes: {e}")

    def _cleanup_downloaded_checkpoint_immediately(self):
        """
        Azure optimization: Immediately cleanup all downloaded checkpoints from temp_dir.
        Called after successful checkpoint loading to ensure local storage doesn't accumulate.

        Note: Only used in non-debug mode for Azure backend.
        """
        if not self.downloaders:
            return

        try:
            logging.info("Triggering immediate temp_dir cleanup across all nodes after successful load...")
            cleanup_futures = [
                d.immediate_cleanup_all_checkpoints.remote()
                for d in self.downloaders
            ]
            ray.get(cleanup_futures, timeout=30)
            logging.info("Azure optimization: All nodes completed immediate temp_dir cleanup")
        except Exception as e:
            logging.error(f"Failed immediate temp_dir cleanup: {e}")
