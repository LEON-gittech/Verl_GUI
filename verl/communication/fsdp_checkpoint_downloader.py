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
FSDP checkpoint downloader for trainer cluster architecture.
Uses Ray's fsdp_downloader resource for node-level distributed downloads.

This solves the race condition issue where using dist.barrier() synchronization
via FSDP workers causes downloads to appear successful but files don't actually
appear on worker nodes. By using dedicated Ray actors with fsdp_downloader: 1,
we ensure one downloader per trainer node with proper ray.get() coordination.
"""

import logging
import shutil
import socket
from pathlib import Path

import ray
from verl.communication.azure_storage_backend import AzureStorageBackend


@ray.remote(num_cpus=0, resources={"fsdp_downloader": 1})
class FSDPCheckpointDownloader:
    """Distributed FSDP checkpoint downloader using fsdp_downloader resource.

    Each trainer GPU node runs one instance, bound by fsdp_downloader resource.
    Downloads FSDP checkpoints to local node storage for worker access.

    Key differences from rollout's CheckpointDownloader:
    - Uses fsdp_downloader resource (trainer nodes) instead of checkpoint_downloader
    - Downloads FSDP sharded checkpoints (no _merged suffix)
    - Stores in fsdp_recovery_dir instead of azure_checkpoints
    """

    def __init__(self, config):
        self.config = config
        self.azure_backend = AzureStorageBackend(config.storage.azure)
        # Use configured fsdp_recovery_dir, with fallback default
        self.local_download_dir = getattr(config.checkpoint, 'fsdp_recovery_dir', '/mnt/local_fsdp_checkpoints') if hasattr(config, 'checkpoint') else '/mnt/local_fsdp_checkpoints'
        self.hostname = socket.gethostname()
        logging.info(f"FSDPCheckpointDownloader initialized on {self.hostname} with download dir: {self.local_download_dir}")

    def download_fsdp_checkpoint(self, checkpoint_name: str) -> str:
        """Download FSDP checkpoint to local node storage.

        Args:
            checkpoint_name: Checkpoint directory name (e.g., "global_step_100")

        Returns:
            str: Path to downloaded FSDP checkpoint directory
        """
        local_checkpoint_path = Path(self.local_download_dir) / checkpoint_name

        # Always remove existing directory to ensure clean download
        # This mirrors the rollout downloader pattern
        if local_checkpoint_path.exists():
            logging.info(f"[{self.hostname}] Removing existing checkpoint at {local_checkpoint_path} before download")
            shutil.rmtree(local_checkpoint_path)

        try:
            # Use storage helper to get proper path with experiment prefix
            # FSDP checkpoints are uploaded with _sharded suffix (see azure_fsdp_checkpoint_manager.py)
            if not checkpoint_name.endswith('_sharded'):
                checkpoint_name_with_suffix = f"{checkpoint_name}_sharded"
            else:
                checkpoint_name_with_suffix = checkpoint_name
            remote_path = self.config.storage.get_checkpoint_path(checkpoint_name_with_suffix)

            logging.info(f"[{self.hostname}] Downloading FSDP checkpoint: {remote_path} -> {local_checkpoint_path}")

            # Check for UPLOADING marker before downloading (FSDP checkpoints use atomic upload)
            uploading_marker = f"{remote_path}/.UPLOADING"
            if self.azure_backend.exists(uploading_marker):
                raise RuntimeError(f"Checkpoint {checkpoint_name} upload is still in progress (UPLOADING marker exists)")

            # Note: check_ready=False because is_directory_ready() expects safetensors files
            # (merged checkpoint format), but FSDP sharded checkpoints use .pt files.
            success = self.azure_backend.download(
                remote_path=remote_path,
                local_path=str(local_checkpoint_path),
                check_ready=False
            )

            if not success:
                error_msg_parts = []
                error_msg_parts.append(f"[{self.hostname}] Failed to download checkpoint {checkpoint_name}")
                error_msg_parts.append(f"Remote path: {remote_path}")
                error_msg_parts.append(f"Local path: {local_checkpoint_path}")
                error_msg_parts.append(f"Storage account: {self.config.storage.azure.storage_account}")
                error_msg_parts.append(f"Container: {self.config.storage.azure.container}")

                full_error_msg = '\n'.join(error_msg_parts)
                raise RuntimeError(full_error_msg)

            logging.info(f"[{self.hostname}] Successfully downloaded FSDP checkpoint: {local_checkpoint_path}")
            return str(local_checkpoint_path)

        except Exception as e:
            # Cleanup partial download on failure
            if local_checkpoint_path.exists():
                shutil.rmtree(local_checkpoint_path)

            logging.error("=" * 80)
            logging.error(f"[{self.hostname}] FSDP CHECKPOINT DOWNLOAD FAILED")
            logging.error("=" * 80)
            logging.error(f"Checkpoint: {checkpoint_name}")
            logging.error(f"Error: {e}")
            if hasattr(e, '__cause__') and e.__cause__:
                logging.error(f"Caused by: {e.__cause__}")
            logging.error("=" * 80)

            raise

    def check_local_checkpoint_exists(self, checkpoint_name: str) -> bool:
        """Check if FSDP checkpoint exists locally on this node.

        Args:
            checkpoint_name: Checkpoint directory name (e.g., "global_step_100")

        Returns:
            bool: True if checkpoint exists
        """
        local_checkpoint_path = Path(self.local_download_dir) / checkpoint_name
        exists = local_checkpoint_path.exists()
        logging.debug(f"[{self.hostname}] Checkpoint {checkpoint_name} exists: {exists}")
        return exists

    def cleanup_old_checkpoints(self, max_checkpoints_to_keep: int = 3):
        """Clean up old checkpoints, keeping only the latest N.

        Args:
            max_checkpoints_to_keep: Number of latest checkpoints to keep
        """
        try:
            checkpoints = []
            download_dir = Path(self.local_download_dir)

            if not download_dir.exists():
                return

            for item in download_dir.iterdir():
                if item.is_dir() and item.name.startswith("global_step_") and not item.name.endswith("_merged"):
                    # Extract step number from global_step_N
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
                logging.info(f"[{self.hostname}] Cleaned up old checkpoint: {path}")

        except Exception as e:
            logging.error(f"[{self.hostname}] Failed to cleanup old checkpoints: {e}")

    def immediate_cleanup_all_checkpoints(self):
        """
        Cleanup all checkpoints in local download directory.
        Called when Azure is empty and we need to start fresh.
        """
        try:
            download_dir = Path(self.local_download_dir)
            cleaned_count = 0

            if download_dir.exists():
                for item in download_dir.iterdir():
                    if item.is_dir() and item.name.startswith("global_step_"):
                        shutil.rmtree(item)
                        cleaned_count += 1
                        logging.info(f"[{self.hostname}] Cleanup: removed {item.name}")

            logging.info(f"[{self.hostname}] Cleanup completed: {cleaned_count} checkpoints removed")
            return {"success": True, "node": self.hostname, "cleaned_count": cleaned_count}

        except Exception as e:
            logging.error(f"[{self.hostname}] Failed cleanup: {e}")
            return {"success": False, "node": self.hostname, "error": str(e), "cleaned_count": 0}

    def get_node_info(self) -> dict:
        """Get information about this downloader node."""
        return {
            "hostname": self.hostname,
            "download_dir": self.local_download_dir,
            "storage_account": self.config.storage.azure.storage_account,
            "container": self.config.storage.azure.container
        }
