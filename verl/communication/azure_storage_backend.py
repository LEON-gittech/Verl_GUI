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
Azure storage backend implementation.

This backend uses Azure blob storage via azcopy for direct cloud operations.
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


import torch

from dataclasses import dataclass

# Import azcopy wrapper directly
from azcopy_wrapper.azcopy_client import AzClient
from azcopy_wrapper.azcopy_utilities import (
    AzRemoteSASLocation,
    AzLocalLocation,
    AzCopyOptions,
    AzListOptions,
    AzRemoveOptions
)


@dataclass
class AzureStorageConfig:
    """Azure Storage configuration class"""
    storage_account: str = ""
    container: str = "checkpoints"
    sas_token: str = ""
    temp_dir: str = "/tmp/azure_checkpoints"
    use_small_files_archive: bool = False  # Enable zip archive for small files (< 1GB) during upload


class AzureStorageBackend:
    """
    Storage backend that uses Azure blob storage via azcopy.

    This backend is suitable for direct cloud storage operations without
    requiring mounted filesystems.
    """

    def __init__(self, config: AzureStorageConfig):
        """
        Initialize Azure storage backend.

        Args:
            config: Azure storage configuration
        """
        self.config = config
        self.az_client = AzClient()  # Create AzClient directly
        self.temp_dir = Path(config.temp_dir)
        self.use_small_files_archive = config.use_small_files_archive
        # Don't create temp_dir here - it will be created lazily when needed
        # This avoids permission issues on CPU-only nodes that don't need it

        logging.info(
            f"AzureStorageBackend initialized for {config.storage_account}/{config.container} "
            f"(small_files_archive={'enabled' if self.use_small_files_archive else 'disabled'})"
        )

    def _ensure_temp_dir(self) -> None:
        """Ensure temp directory exists. Called lazily when needed."""
        if not self.temp_dir.exists():
            try:
                self.temp_dir.mkdir(parents=True, exist_ok=True)
                logging.info(f"Created temp directory: {self.temp_dir}")
            except PermissionError as e:
                logging.error(f"Failed to create temp directory {self.temp_dir}: {e}")
                raise

    def _get_remote_location(self, path: str) -> AzRemoteSASLocation:
        """Convert path to AzRemoteSASLocation."""
        
        # Ensure path doesn't start with /
        path = path.lstrip("/")
        
        return AzRemoteSASLocation(
            storage_account=self.config.storage_account,
            container=self.config.container,
            path=path,
            sas_token=self.config.sas_token
        )

    def save(self, data: Any, path: str, format: str = "torch") -> None:
        """Save data to Azure storage."""
        import time

        # Ensure temp directory exists
        self._ensure_temp_dir()

        # Create temp file
        temp_file = self.temp_dir / f"temp_{os.getpid()}_{Path(path).name}"

        try:
            # Save to temp file
            serialize_start = time.time()
            if format == "torch":
                torch.save(data, temp_file)
            elif format == "safetensors":
                # Hybrid format: safetensors for tensors, pickle for metadata
                self._save_safetensors_hybrid(data, temp_file)
            elif format == "json":
                with open(temp_file, "w") as f:
                    json.dump(data, f, indent=2)
            elif format == "text":
                with open(temp_file, "w") as f:
                    f.write(str(data))
            else:
                raise ValueError(f"Unsupported format: {format}")

            serialize_time = time.time() - serialize_start
            file_size_mb = temp_file.stat().st_size / (1024 * 1024) if temp_file.exists() else 0
            format_label = "safetensors" if format == "safetensors" else "torch.save()"
            logging.info(f"    ⏱️  {format_label} serialization: {serialize_time:.3f}s, file size: {file_size_mb:.1f}MB")

            # Upload temp file to Azure using backend's upload method
            upload_start = time.time()
            success = self.upload(str(temp_file), path)
            upload_time = time.time() - upload_start

            if not success:
                raise Exception(f"Failed to upload to Azure: {path}")

            upload_speed_mbps = file_size_mb / upload_time if upload_time > 0 else 0
            logging.info(f"    ⏱️  Azure upload: {upload_time:.3f}s ({upload_speed_mbps:.1f} MB/s)")

        finally:
            # Clean up temp file
            if temp_file.exists():
                temp_file.unlink()

    def load(self, path: str, format: str = "torch") -> Any:
        """Load data from Azure storage."""
        # Ensure temp directory exists
        self._ensure_temp_dir()

        # Create temp file for download
        temp_file = self.temp_dir / f"temp_{os.getpid()}_{Path(path).name}"

        try:
            # Download from Azure using backend's download method
            success = self.download(path, str(temp_file))
            if not success:
                raise Exception(f"Failed to download from Azure: {path}")

            # Load from temp file
            if format == "torch":
                # PyTorch 2.6+ requires weights_only=False for custom objects like DataProto
                return torch.load(temp_file, map_location=torch.device("cpu"), weights_only=False)
            elif format == "safetensors":
                # Hybrid format: load from safetensors + metadata pickle
                return self._load_safetensors_hybrid(temp_file)
            elif format == "json":
                with open(temp_file, "r") as f:
                    return json.load(f)
            elif format == "text":
                with open(temp_file, "r") as f:
                    return f.read()
            else:
                raise ValueError(f"Unsupported format: {format}")

        except Exception as e:
            logging.error(f"Failed to load {path}: {e}")
            raise

        finally:
            # Clean up temp file
            if temp_file.exists():
                temp_file.unlink()

    def exists(self, path: str) -> bool:
        """Check if path exists in Azure storage."""
        try:
            # Check if it's a directory by listing contents
            items = self.list(path, "*")
            if items:
                logging.debug(f"Path exists as directory: {path}")
                return True
            
            # Check if it's a file by listing parent directory
            path_parts = path.rstrip('/').split('/')
            if len(path_parts) > 1:
                parent_path = '/'.join(path_parts[:-1])
                filename = path_parts[-1]
                
                # List parent directory and check for exact filename match
                parent_items = self.list(parent_path, filename)
                for item in parent_items:
                    # Extract just the filename from the full path
                    item_name = item.split('/')[-1]
                    if item_name == filename:
                        logging.debug(f"File exists: {path}")
                        return True
            
            logging.debug(f"Path not found: {path}")
            return False

        except Exception as e:
            logging.debug(f"Error checking existence of {path}: {e}")
            return False

    def delete(self, path: str) -> None:
        """Delete file or directory from Azure storage."""
        try:
            # Check if path exists first
            if not self.exists(path):
                logging.debug(f"Path not found, nothing to delete: {path}")
                return
            
            remote_location = self._get_remote_location(path)
            
            # Always use recursive=True - works for both files and directories
            remove_options = AzRemoveOptions(
                recursive=True
            )
            
            result = self.az_client.remove(
                location=remote_location,
                remove_options=remove_options
            )
            
            if result.completed:
                logging.info(f"Successfully deleted {path}")
            else:
                logging.warning(f"Failed to delete {path}: {result.error_msg}")
                
        except Exception as e:
            logging.warning(f"Failed to delete {path}: {e}")

    def list(self, prefix: str, pattern: str = "*") -> List[str]:
        """List files matching pattern under prefix."""
        try:
            import fnmatch
            
            remote_location = self._get_remote_location(prefix)
            
            list_options = AzListOptions(
                output_type="json",
                properties="Path"
            )
            
            list_result = self.az_client.list(
                location=remote_location,
                list_options=list_options
            )

            if not list_result.completed:
                return []

            matches = []
            for item in list_result.items:
                # Azure returns paths relative to the listed location
                relative_path = item.get("Path", "")
                if not relative_path:
                    continue
                    
                # Construct full path by combining prefix with relative path
                full_path = f"{prefix}/{relative_path}" if prefix else relative_path
                
                # Use fnmatch for proper glob pattern matching
                if fnmatch.fnmatch(relative_path, pattern):
                    matches.append(full_path)

            return sorted(matches)

        except Exception as e:
            logging.warning(f"Failed to list files under {prefix}: {e}")
            return []

    def upload(self, local_path: str, remote_path: str, atomic: bool = False) -> bool:
        """
        Upload file or directory from local to Azure.
        
        Args:
            local_path: Local file or directory path
            remote_path: Azure blob path (without container/account prefix)
            atomic: If True, use atomic upload for directories (with UPLOADING marker)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            local_path_obj = Path(local_path)
            
            if local_path_obj.is_file():
                # Upload single file
                local_location = AzLocalLocation(path=local_path)
                remote_location = self._get_remote_location(remote_path)

                # Optimized transfer options for large files
                # Note: block-size-mb is controlled via AZCOPY_CONCURRENCY_VALUE env var
                transfer_options = AzCopyOptions(
                    overwrite_existing=True,
                    put_md5=False,  # Skip MD5 calculation for speed (can enable for verification)
                )

                # Log file size for performance tracking
                file_size_mb = local_path_obj.stat().st_size / (1024 * 1024)
                logging.info(f"Uploading file: {local_path} ({file_size_mb:.1f}MB) to Azure: {remote_path}")

                result = self.az_client.copy_with_retry(
                    src=local_location,
                    dest=remote_location,
                    transfer_options=transfer_options,
                    max_retries=3,
                    retry_delay=2.0,
                    backoff_factor=2.0
                )
                
                if result.completed:
                    logging.debug(f"Successfully uploaded file {local_path} to {remote_path}")
                    return True
                else:
                    error_msg = f"Failed to upload file {local_path} to {remote_path}: {result.error_msg}"
                    logging.error(error_msg)
                    # Log detailed error if available
                    if hasattr(result, 'full_error_details') and result.full_error_details:
                        logging.error(f"Detailed error information:\n{result.full_error_details}")
                    return False
                    
            elif local_path_obj.is_dir():
                # Upload directory with optional atomic mode
                if atomic:
                    # Atomic upload with temp staging directory:
                    # 1. Create temp dir
                    # 2. Copy large files (>= 1GB) to temp dir
                    # 3. Create zip of small files (< 1GB) in temp dir
                    # 4. Upload temp dir to Azure
                    # 5. Clean up temp dir (regardless of success/failure)

                    # Ensure no double slashes when concatenating paths
                    remote_path_clean = remote_path.rstrip('/')
                    uploading_marker_path = f"{remote_path_clean}/.UPLOADING"

                    # Step 1: Create UPLOADING marker to indicate upload in progress
                    marker_content = {
                        "status": "uploading",
                        "start_time": time.time(),
                        "source_path": str(local_path_obj),
                        "pid": os.getpid()
                    }

                    try:
                        self.save(marker_content, uploading_marker_path, format="json")
                        logging.debug(f"Created UPLOADING marker at {uploading_marker_path}")
                    except Exception as e:
                        logging.error(f"Failed to create UPLOADING marker: {e}")
                        return False

                    # Step 2: Create temporary staging directory
                    temp_staging_dir = None
                    try:
                        temp_staging_dir = tempfile.mkdtemp(prefix=f"azure_upload_{local_path_obj.name}_")
                        temp_staging_path = Path(temp_staging_dir)
                        logging.info(f"Created temp staging directory: {temp_staging_dir}")

                        # Step 3: Prepare staging directory with optional zip archive optimization
                        if self.use_small_files_archive:
                            # Separate files by size and create zip archive for small files
                            size_threshold_bytes = int(1.0 * 1024 * 1024 * 1024)  # 1GB
                            small_files = []
                            large_files = []

                            # Scan all files and categorize
                            for file_path in local_path_obj.rglob('*'):
                                if file_path.is_file():
                                    file_size = file_path.stat().st_size
                                    rel_path = file_path.relative_to(local_path_obj)
                                    if file_size < size_threshold_bytes:
                                        small_files.append((file_path, rel_path))
                                    else:
                                        large_files.append((file_path, rel_path))

                            logging.info(f"File categorization: {len(small_files)} small files (< 1GB), {len(large_files)} large files (>= 1GB)")

                            # Step 4: Copy large files to temp staging directory
                            for src_path, rel_path in large_files:
                                dest_path = temp_staging_path / rel_path
                                dest_path.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(src_path, dest_path)
                                logging.debug(f"Copied large file: {rel_path}")

                            # Step 5: Create zip archive of small files in temp staging directory
                            if small_files:
                                import zipfile
                                zip_path = temp_staging_path / "small_files.zip"

                                logging.info(f"Creating archive of {len(small_files)} small files in staging dir")
                                with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                                    for src_path, rel_path in small_files:
                                        zipf.write(src_path, arcname=rel_path)
                                        logging.debug(f"Archived: {rel_path}")

                                zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
                                logging.info(f"Created archive: small_files.zip ({zip_size_mb:.1f}MB, {len(small_files)} files)")
                        else:
                            # Copy all files directly without zip archive
                            for file_path in local_path_obj.rglob('*'):
                                if file_path.is_file():
                                    rel_path = file_path.relative_to(local_path_obj)
                                    dest_path = temp_staging_path / rel_path
                                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copy2(file_path, dest_path)
                                    logging.debug(f"Copied file: {rel_path}")

                            logging.info(f"Copied all files directly (zip archive disabled)")

                        # Step 6: Upload temp staging directory to Azure
                        local_location = AzLocalLocation(path=str(temp_staging_path))
                        remote_location = self._get_remote_location(remote_path)

                        # Optimized transfer options
                        transfer_options = AzCopyOptions(
                            overwrite_existing=True,
                            recursive=True,
                            as_subdir=False,  # Prevent nested directories
                            put_md5=False,    # Skip MD5 for speed
                        )

                        # Calculate staging directory size
                        staging_size_mb = sum(f.stat().st_size for f in temp_staging_path.rglob('*') if f.is_file()) / (1024 * 1024)
                        logging.info(f"Uploading staging directory ({staging_size_mb:.1f}MB) to Azure: {remote_path}")

                        result = self.az_client.copy_with_retry(
                            src=local_location,
                            dest=remote_location,
                            transfer_options=transfer_options,
                            max_retries=3,
                            retry_delay=2.0,
                            backoff_factor=2.0
                        )

                        if not result.completed:
                            logging.error(f"Failed to upload staging directory: {result.error_msg}")
                            # Leave UPLOADING marker in place to indicate failed upload
                            return False

                        # Step 7: Remove UPLOADING marker to indicate upload complete
                        try:
                            self.delete(uploading_marker_path)
                            logging.debug(f"Removed UPLOADING marker, directory ready: {remote_path}")
                        except Exception as e:
                            logging.error(f"Failed to remove UPLOADING marker: {e}")
                            # Upload succeeded but marker removal failed - this is critical
                            return False

                        logging.info(f"Successfully uploaded directory atomically: {local_path} -> {remote_path}")
                        return True

                    except subprocess.CalledProcessError as e:
                        error_details = getattr(e, 'output', str(e))
                        logging.error(f"AzCopy upload failed for {local_path} to {remote_path}")
                        logging.error(f"Error details: {error_details}")
                        return False
                    except Exception as e:
                        logging.error(f"Unexpected error during upload: {e}")
                        return False
                    finally:
                        # Step 8: Always clean up temp staging directory
                        if temp_staging_dir and Path(temp_staging_dir).exists():
                            shutil.rmtree(temp_staging_dir)
                            logging.debug(f"Cleaned up temp staging directory: {temp_staging_dir}")
                    
                else:
                    # Non-atomic upload (original behavior)
                    local_location = AzLocalLocation(path=str(local_path_obj))
                    remote_location = self._get_remote_location(remote_path)

                    # Optimized transfer options
                    transfer_options = AzCopyOptions(
                        overwrite_existing=True,
                        recursive=True,
                        as_subdir=False,  # Prevent nested directories
                        put_md5=False,    # Skip MD5 for speed
                    )

                    # Log directory size for performance tracking
                    dir_size_mb = sum(f.stat().st_size for f in local_path_obj.rglob('*') if f.is_file()) / (1024 * 1024)
                    logging.info(f"Uploading directory (non-atomic): {local_path} ({dir_size_mb:.1f}MB) to Azure: {remote_path}")
                    
                    result = self.az_client.copy_with_retry(
                        src=local_location,
                        dest=remote_location,
                        transfer_options=transfer_options,
                        max_retries=3,
                        retry_delay=2.0,
                        backoff_factor=2.0
                    )
                    
                    if result.completed:
                        logging.debug(f"Successfully uploaded directory {local_path} to {remote_path}")
                        return True
                    else:
                        logging.error(f"Failed to upload directory {local_path}: {result.error_msg}")
                        return False
            else:
                logging.error(f"Local path {local_path} is neither a file nor a directory")
                return False
                
        except Exception as e:
            logging.error(f"Error uploading {local_path} to {remote_path}: {e}")
            return False
    
    def is_directory_ready(self, remote_path: str) -> bool:
        """
        Check if a directory is ready for reading (has content and no UPLOADING marker).

        With zip-based optimization (when use_small_files_archive=True):
        - Large files (>= 1GB) are uploaded individually
        - Small files (< 1GB) are archived in small_files.zip
        - Validates either individual safetensor files or zip archive presence

        Without zip optimization (when use_small_files_archive=False):
        - All files uploaded individually
        - Validates all safetensor shards are present

        Args:
            remote_path: Remote directory path to check

        Returns:
            True if directory has complete content and upload is complete, False otherwise
        """
        import re

        # Check if upload is complete (no UPLOADING marker)
        remote_path_clean = remote_path.rstrip('/')
        uploading_marker_path = f"{remote_path_clean}/.UPLOADING"

        if self.exists(uploading_marker_path):
            # Upload still in progress
            return False

        # Marker is gone - now verify directory has complete content
        try:
            files = self.list(remote_path, "*")

            # Check if small_files.zip exists (only relevant when feature is enabled)
            has_zip = any("small_files.zip" in f for f in files) if self.use_small_files_archive else False

            # Find safetensor files with pattern model-NNNNN-of-NNNNN.safetensors
            safetensor_pattern = re.compile(r'model-(\d+)-of-(\d+)\.safetensors')
            expected_total = None
            found_indices = set()

            for file_path in files:
                filename = file_path.split('/')[-1]
                match = safetensor_pattern.match(filename)
                if match:
                    index = int(match.group(1))
                    total = int(match.group(2))

                    # All safetensor files should have same total
                    if expected_total is None:
                        expected_total = total
                    elif expected_total != total:
                        logging.error(f"Inconsistent safetensor counts: expected {expected_total}, found {total} in {filename}")
                        return False

                    found_indices.add(index)

            if expected_total is None:
                # No safetensor files found - check if zip exists (only when feature enabled)
                if has_zip:
                    logging.debug(f"Directory ready: {remote_path} has small_files.zip (no large safetensors)")
                    return True
                else:
                    logging.debug(f"No content found in {remote_path}")
                    return False

            # We have safetensor files - verify completeness based on upload mode
            if self.use_small_files_archive and has_zip:
                # Zip optimization enabled: some shards might be in zip, some as individual files
                # If zip exists, assume small shards are there; only verify large shards are found
                if len(found_indices) > 0:
                    logging.debug(f"Directory ready: {remote_path} has {len(found_indices)} large safetensor files + small_files.zip")
                    return True
                else:
                    # Has zip but no large safetensors found - all must be in zip
                    logging.debug(f"Directory ready: {remote_path} has all files in small_files.zip")
                    return True
            else:
                # Zip optimization disabled or no zip found: verify all safetensor shards are present individually
                expected_indices = set(range(1, expected_total + 1))
                if found_indices != expected_indices:
                    missing = expected_indices - found_indices
                    logging.debug(f"Incomplete safetensors: expected {expected_total}, have {len(found_indices)}, missing indices: {sorted(missing)}")
                    return False

                logging.debug(f"Directory ready: {remote_path} has all {expected_total} safetensor files")
                return True

        except Exception as e:
            logging.debug(f"Error checking directory readiness: {e}")
            return False
    
    def wait_for_directory_ready(self, remote_path: str, timeout: int = 600, poll_interval: int = 5) -> bool:
        """
        Wait for a directory to be ready (has all safetensors files and UPLOADING marker removed).

        Args:
            remote_path: Remote directory path to check
            timeout: Maximum time to wait in seconds
            poll_interval: How often to check in seconds

        Returns:
            True if directory is ready with complete files, False if timeout
        """
        start_time = time.time()

        logging.info(f"Waiting for directory to be ready: {remote_path}")

        while time.time() - start_time < timeout:
            # Use is_directory_ready which checks both marker and file completeness
            if self.is_directory_ready(remote_path):
                logging.info(f"Directory is ready: {remote_path}")
                return True

            elapsed = time.time() - start_time
            if int(elapsed) % 30 == 0 and int(elapsed) > 0:  # Log every 30 seconds
                logging.info(f"Still waiting for upload to complete... ({elapsed:.0f}s elapsed)")

            time.sleep(poll_interval)

        logging.error(f"Timeout waiting for directory ready after {timeout} seconds: {remote_path}")
        return False
    
    def download(self, remote_path: str, local_path: str, check_ready: bool = False) -> bool:
        """
        Download file or directory from Azure to local.
        
        Args:
            remote_path: Azure blob path (without container/account prefix)
            local_path: Local file or directory path
            check_ready: If True, wait for directory to be ready before downloading
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if remote path exists
            if not self.exists(remote_path):
                logging.error(f"Remote path does not exist: {remote_path}")
                return False
            
            local_path_obj = Path(local_path)
            
            # Check if it's a directory by listing its contents
            dir_contents = self.list(remote_path, "*")
            is_directory = len(dir_contents) > 0
            
            if not is_directory:
                # Download single file
                # Ensure parent directory exists
                local_path_obj.parent.mkdir(parents=True, exist_ok=True)
                
                remote_location = self._get_remote_location(remote_path)
                local_location = AzLocalLocation(path=local_path)
                transfer_options = AzCopyOptions(overwrite_existing=True)
                
                result = self.az_client.copy_with_retry(
                    src=remote_location,
                    dest=local_location,
                    transfer_options=transfer_options,
                    max_retries=3,
                    retry_delay=2.0,
                    backoff_factor=2.0
                )
                
                if result.completed:
                    logging.debug(f"Successfully downloaded file {remote_path} to {local_path}")
                    return True
                else:
                    error_msg = f"Failed to download file {remote_path} to {local_path}: {result.error_msg}"
                    logging.error(error_msg)
                    # Log detailed error if available
                    if hasattr(result, 'full_error_details') and result.full_error_details:
                        logging.error(f"Detailed error information:\n{result.full_error_details}")
                    return False
                    
            else:
                # Download directory with atomic marker-based approach (unified with upload logic)
                # If check_ready is True, wait for directory to be ready
                if check_ready:
                    if not self.wait_for_directory_ready(remote_path):
                        logging.error(f"Directory not ready or timeout: {remote_path}")
                        return False
                
                # Check for interrupted download and clean up
                downloading_marker = local_path_obj / ".DOWNLOADING"
                if downloading_marker.exists():
                    logging.warning(f"Found interrupted download marker, cleaning up: {local_path}")
                    if local_path_obj.exists():
                        shutil.rmtree(local_path_obj)
                
                # If target already exists and no marker, check if it's complete
                if local_path_obj.exists() and not downloading_marker.exists():
                    logging.info(f"Target directory already exists and appears complete: {local_path}")
                    return True
                
                # Create target directory and downloading marker (atomic start)
                local_path_obj.mkdir(parents=True, exist_ok=True)
                downloading_marker.touch()
                logging.debug(f"Created downloading marker: {downloading_marker}")
                
                try:
                    # Direct download to final location (same as upload logic)
                    remote_location = self._get_remote_location(remote_path)
                    local_location = AzLocalLocation(path=str(local_path_obj))
                    transfer_options = AzCopyOptions(
                        overwrite_existing=True,
                        recursive=True,
                        as_subdir=False  # Prevent nested directories during download
                    )
                    
                    result = self.az_client.copy_with_retry(
                        src=remote_location,
                        dest=local_location,
                        transfer_options=transfer_options,
                        max_retries=3,
                        retry_delay=2.0,
                        backoff_factor=2.0
                    )
                    
                    if not result.completed:
                        error_msg = f"Failed to download directory {remote_path} to {local_path}: {result.error_msg}"
                        logging.error(error_msg)
                        # Log detailed error if available
                        if hasattr(result, 'full_error_details') and result.full_error_details:
                            logging.error(f"Detailed error information:\n{result.full_error_details}")
                        # Clean up failed download completely
                        if local_path_obj.exists():
                            shutil.rmtree(local_path_obj)
                        return False

                    # Extract small files archive if present
                    self._extract_small_files_archive(local_path_obj)

                    # Remove downloading marker (atomic completion)
                    if downloading_marker.exists():
                        downloading_marker.unlink()
                    logging.debug(f"Successfully downloaded directory {remote_path} to {local_path}")
                    return True
                    
                except Exception as e:
                    logging.error(f"Exception during directory download: {e}")
                    # Clean up failed download completely
                    if local_path_obj.exists():
                        shutil.rmtree(local_path_obj)
                    raise
                
        except Exception as e:
            logging.error(f"Error downloading {remote_path} to {local_path}: {e}")
            return False

    def _extract_small_files_archive(self, directory: Path) -> bool:
        """
        Extract and remove small_files.zip archive in a directory.
        Only performs extraction if use_small_files_archive feature is enabled.

        Args:
            directory: Directory containing the zip archive

        Returns:
            bool: True if extraction successful, False if feature disabled or no zip or extraction failed
        """
        # Skip extraction if feature is disabled
        if not self.use_small_files_archive:
            logging.debug(f"Small files archive feature disabled, skipping extraction in {directory}")
            return False

        import zipfile

        zip_path = directory / "small_files.zip"

        if not zip_path.exists():
            logging.debug(f"No small_files.zip found in {directory}")
            return False

        try:
            logging.info(f"Extracting archive: {zip_path.name}")
            with zipfile.ZipFile(zip_path, 'r') as zipf:
                file_list = zipf.namelist()
                logging.info(f"Extracting {len(file_list)} files from archive")
                zipf.extractall(directory)

            # Remove the zip file after successful extraction
            zip_path.unlink()
            logging.info(f"Successfully extracted and removed archive: {zip_path.name}")
            return True

        except Exception as e:
            logging.error(f"Failed to extract archive {zip_path}: {e}")
            return False

    def _save_safetensors_hybrid(self, data: Any, base_path: Path) -> None:
        """
        Save data using hybrid safetensors format for performance.

        Large tensors (95% of data) → safetensors (9-12x faster)
        Small metadata (5% of data) → pickle

        Args:
            data: DataProto object to save
            base_path: Base file path (will create .tensors and .meta files)
        """
        try:
            from safetensors.torch import save_file
        except ImportError:
            raise ImportError(
                "safetensors is required for hybrid format. "
                "Install with: pip install safetensors"
            )

        from verl.protocol import DataProto

        if not isinstance(data, DataProto):
            # Fallback to regular torch.save for non-DataProto objects
            torch.save(data, base_path)
            return

        # Separate tensors from metadata
        tensor_dict = {}

        # Add batch tensors (largest data - ~95%)
        if data.batch is not None:
            for key, value in data.batch.batch.items():
                if isinstance(value, torch.Tensor):
                    # Flatten position_ids to 2D if needed: [B, 3, L] → [B, 3*L]
                    if value.dim() == 3:
                        B, D, L = value.shape
                        value = value.reshape(B, D * L)
                    tensor_dict[f"batch.{key}"] = value

        # Add convertible non_tensor_batch arrays (numeric types only)
        if hasattr(data, 'non_tensor_batch') and data.non_tensor_batch:
            for key, value in data.non_tensor_batch.items():
                if value is not None and hasattr(value, 'dtype'):
                    # Only include numeric dtypes (int, float)
                    if value.dtype.kind in ['i', 'u', 'f']:  # int, uint, float
                        tensor_dict[f"non_tensor.{key}"] = torch.from_numpy(value)

        # Save tensors with safetensors (fast zero-copy)
        tensors_file = base_path.parent / f"{base_path.stem}.tensors"
        save_file(tensor_dict, str(tensors_file))

        # Save metadata with pickle (small, contains object arrays and meta_info)
        metadata = {
            'non_tensor_batch': {
                k: v for k, v in (data.non_tensor_batch or {}).items()
                if v is None or not hasattr(v, 'dtype') or v.dtype.kind not in ['i', 'u', 'f']
            },
            'meta_info': data.meta_info if hasattr(data, 'meta_info') else None,
            'tensor_shapes': {k: list(v.shape) for k, v in tensor_dict.items() if 'position_ids' in k},
        }

        meta_file = base_path.parent / f"{base_path.stem}.meta"
        torch.save(metadata, meta_file)

        # Create a marker file to indicate hybrid format
        marker_file = base_path.parent / f"{base_path.stem}.safetensors_hybrid"
        marker_file.touch()

    def _load_safetensors_hybrid(self, base_path: Path) -> Any:
        """
        Load data from hybrid safetensors format.

        Returns:
            DataProto object reconstructed from tensors + metadata
        """
        try:
            from safetensors.torch import load_file
        except ImportError:
            raise ImportError(
                "safetensors is required for hybrid format. "
                "Install with: pip install safetensors"
            )

        from verl.protocol import DataProto
        import numpy as np

        # Check if hybrid format exists
        marker_file = base_path.parent / f"{base_path.stem}.safetensors_hybrid"
        if not marker_file.exists():
            # Fallback to regular torch.load
            return torch.load(base_path, map_location=torch.device("cpu"), weights_only=False)

        # Load tensors from safetensors (fast)
        tensors_file = base_path.parent / f"{base_path.stem}.tensors"
        tensor_dict = load_file(str(tensors_file), device="cpu")

        # Load metadata from pickle
        meta_file = base_path.parent / f"{base_path.stem}.meta"
        metadata = torch.load(meta_file, map_location=torch.device("cpu"), weights_only=False)

        # Reconstruct batch tensors
        batch_tensors = {}
        for key, value in tensor_dict.items():
            if key.startswith("batch."):
                tensor_key = key[6:]  # Remove "batch." prefix

                # Reshape position_ids if needed
                if tensor_key == "position_ids" and tensor_key in metadata['tensor_shapes']:
                    original_shape = metadata['tensor_shapes'][f"batch.{tensor_key}"]
                    if len(original_shape) == 3:
                        B, D_times_L = value.shape
                        D = original_shape[1]
                        L = D_times_L // D
                        value = value.reshape(B, D, L)

                batch_tensors[tensor_key] = value

        # Reconstruct non_tensor_batch
        non_tensor_batch = metadata['non_tensor_batch'].copy()
        for key, value in tensor_dict.items():
            if key.startswith("non_tensor."):
                array_key = key[11:]  # Remove "non_tensor." prefix
                non_tensor_batch[array_key] = value.numpy()

        # Reconstruct DataProto
        return DataProto.from_dict(
            tensors=batch_tensors,
            non_tensors=non_tensor_batch,
            meta_info=metadata['meta_info']
        )
