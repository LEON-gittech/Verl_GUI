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
Distributed checkpoint downloader for rollout cluster architecture.
Uses Ray's checkpoint_downloader resource for node-level distributed downloads.
"""

import logging
import shutil
import time
from pathlib import Path
from typing import List

import ray
from verl.communication.azure_storage_backend import AzureStorageBackend


@ray.remote(num_cpus=0, resources={"checkpoint_downloader": 1})
class CheckpointDownloader:
    """Distributed checkpoint downloader using existing infrastructure
    
    Each GPU node runs one instance, bound by checkpoint_downloader resource.
    Downloads merged checkpoints to local node storage for worker access.
    """
    
    def __init__(self, config):
        self.config = config  # Store config for helper methods
        self.azure_backend = AzureStorageBackend(config.storage.azure)
        self.local_download_dir = getattr(config.storage.azure, "temp_dir", "/tmp/azure_checkpoints")
        logging.info(f"CheckpointDownloader initialized with download dir: {self.local_download_dir}")
        
    def download_merged_checkpoint(self, checkpoint_version: str) -> str:
        """Download merged checkpoint to local node storage
        
        Args:
            checkpoint_version: Checkpoint version with _merged suffix (e.g., "global_step_100_merged")
            
        Returns:
            str: Path to downloaded HuggingFace checkpoint directory
        """
        # Validate that checkpoint_version has the expected format for merged checkpoints
        if not checkpoint_version.endswith("_merged"):
            raise ValueError(f"Expected checkpoint name to end with '_merged', got: {checkpoint_version}")
        
        local_checkpoint_path = Path(self.local_download_dir) / checkpoint_version
        
        # HuggingFace checkpoint is directly in merged directory (no subdirectory)
        hf_checkpoint_path = local_checkpoint_path
        
        # Always remove existing directory to ensure clean download
        # Backend's atomic mechanism will handle the download properly
        if hf_checkpoint_path.exists():
            logging.info(f"Removing existing checkpoint at {hf_checkpoint_path} before download")
            shutil.rmtree(hf_checkpoint_path)
        
        try:
            # DO NOT create directory here - let azure_backend.download handle it atomically
            # This prevents race condition where directory exists but download hasn't started
            
            # Download entire HuggingFace directory from Azure
            # The HF checkpoint is stored at the configured checkpoint path
            # checkpoint_version already includes _merged suffix (validated above)
            # Use storage helper to get proper path with experiment prefix
            # CRITICAL: No trailing slash - must match path format used in wait_for_directory_ready
            remote_path = self.config.storage.get_checkpoint_path(checkpoint_version)
            success = self.azure_backend.download(
                remote_path=remote_path,
                local_path=str(hf_checkpoint_path),
                check_ready=True  # Wait for atomic upload to complete (remove .UPLOADING marker)
            )

            if not success:
                # Build detailed error message for debugging
                error_msg_parts = []
                error_msg_parts.append(f"Failed to download checkpoint {checkpoint_version}")
                error_msg_parts.append(f"Remote path: {remote_path}")
                error_msg_parts.append(f"Local path: {hf_checkpoint_path}")
                error_msg_parts.append(f"Storage account: {self.config.storage.azure.storage_account}")
                error_msg_parts.append(f"Container: {self.config.storage.azure.container}")
                error_msg_parts.append("Check the logs above for detailed azcopy error information")

                full_error_msg = '\n'.join(error_msg_parts)
                raise RuntimeError(full_error_msg)
                
            downloaded_path = str(hf_checkpoint_path)
            
            # Download is atomic - no success marker needed
            
            logging.info(f"Node completed merged checkpoint download: {downloaded_path}")
            return str(downloaded_path)
            
        except Exception as e:
            # Cleanup partial download on failure
            if local_checkpoint_path.exists():
                shutil.rmtree(local_checkpoint_path)

            # Log comprehensive error information
            logging.error("=" * 80)
            logging.error("CHECKPOINT DOWNLOAD FAILED")
            logging.error("=" * 80)
            logging.error(f"Checkpoint: {checkpoint_version}")
            logging.error(f"Error: {e}")
            if hasattr(e, '__cause__') and e.__cause__:
                logging.error(f"Caused by: {e.__cause__}")
            logging.error("=" * 80)

            raise

    def check_local_checkpoint_exists(self, checkpoint_version: str) -> bool:
        """Check if merged checkpoint exists locally on this node
        
        Args:
            checkpoint_version: Checkpoint version with _merged suffix (e.g., "global_step_100_merged")
            
        Returns:
            bool: True if checkpoint exists
        """
        # Validate that checkpoint_version has the expected format for merged checkpoints
        if not checkpoint_version.endswith("_merged"):
            raise ValueError(f"Expected checkpoint name to end with '_merged', got: {checkpoint_version}")
        
        local_checkpoint_path = Path(self.local_download_dir) / checkpoint_version
        # Simply check if directory exists - backend handles validity
        return local_checkpoint_path.exists()

    def cleanup_old_checkpoints(self, max_checkpoints_to_keep: int = 3):
        """Clean up old checkpoints, keeping only the latest N
        
        Args:
            max_checkpoints_to_keep: Number of latest checkpoints to keep
        """
        try:
            checkpoints = []
            for item in Path(self.local_download_dir).iterdir():
                if item.is_dir() and item.name.endswith("_merged"):
                    # Extract step number from global_step_N_merged
                    parts = item.name.split("_")
                    if len(parts) >= 3 and parts[0] == "global" and parts[1] == "step":
                        try:
                            step = int(parts[2])
                            checkpoints.append((step, item))
                        except ValueError:
                            continue
            
            # Sort by step number, delete older ones
            checkpoints.sort(key=lambda x: x[0], reverse=True)
            for step, path in checkpoints[max_checkpoints_to_keep:]:
                shutil.rmtree(path)
                logging.info(f"Cleaned up old checkpoint: {path}")
                
        except Exception as e:
            logging.error(f"Failed to cleanup old checkpoints: {e}")
    
    def immediate_cleanup_all_checkpoints(self):
        """
        Azure optimization: Immediately cleanup all checkpoints in temp_dir
        Called after checkpoint loading to ensure local storage doesn't accumulate
        """
        try:
            temp_dir_path = Path(self.local_download_dir)  # /mnt/azure_checkpoints
            cleaned_count = 0
            
            if temp_dir_path.exists():
                for item in temp_dir_path.iterdir():
                    if item.is_dir() and item.name.endswith("_merged"):
                        shutil.rmtree(item)
                        cleaned_count += 1
                        logging.info(f"Azure immediate cleanup: removed {item.name}")
            
            logging.info(f"Azure immediate cleanup completed: {cleaned_count} checkpoints removed from temp_dir")
            
        except Exception as e:
            logging.error(f"Failed immediate cleanup of temp_dir: {e}")
            raise


