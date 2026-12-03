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
Filesystem storage backend implementation.

This backend uses a mounted filesystem (e.g., blobfuse, NFS) for storage operations.
It implements atomic writes and follows the same patterns as the original SharedCache.
"""

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch



class FilesystemStorageBackend:
    """
    Storage backend that uses a mounted filesystem.
    
    This is suitable for environments where cloud storage is mounted locally
    (e.g., Azure blob mounted via blobfuse, or shared NFS).
    """
    
    def __init__(self, root_path: str):
        """
        Initialize filesystem backend.
        
        Args:
            root_path: Root directory for all storage operations
        """
        self.root_path = Path(root_path).resolve()
        self.root_path.mkdir(parents=True, exist_ok=True)
        logging.info(f"FilesystemStorageBackend initialized with root: {self.root_path}")
    
    def _get_full_path(self, path: str) -> Path:
        """Convert relative path to full path under root."""
        return self.root_path / path
    
    def save(self, data: Any, path: str, format: str = "torch") -> None:
        """Save data to filesystem."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "torch":
            torch.save(data, full_path)
        elif format == "json":
            with open(full_path, "w") as f:
                json.dump(data, f, indent=2)
        elif format == "text":
            with open(full_path, "w") as f:
                f.write(str(data))
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def load(self, path: str, format: str = "torch") -> Any:
        """Load data from filesystem."""
        full_path = self._get_full_path(path)

        if not full_path.exists():
            return None

        if format == "torch":
            # PyTorch 2.6+ requires weights_only=False for custom objects like DataProto
            return torch.load(full_path, map_location=torch.device("cpu"), weights_only=False)
        elif format == "json":
            with open(full_path, "r") as f:
                return json.load(f)
        elif format == "text":
            with open(full_path, "r") as f:
                return f.read()
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def exists(self, path: str) -> bool:
        """Check if path exists."""
        return self._get_full_path(path).exists()
    
    def delete(self, path: str) -> None:
        """Delete file or directory."""
        full_path = self._get_full_path(path)
        
        if full_path.is_file():
            full_path.unlink(missing_ok=True)
        elif full_path.is_dir():
            shutil.rmtree(full_path, ignore_errors=True)
    
    def list(self, prefix: str, pattern: str = "*") -> List[str]:
        """List files matching pattern under prefix."""
        prefix_path = self._get_full_path(prefix)
        
        if not prefix_path.exists():
            return []
        
        # Use glob to find matching files
        matches = []
        for match in prefix_path.glob(pattern):
            if match.is_file():
                # Return relative path from root
                relative_path = match.relative_to(self.root_path)
                matches.append(str(relative_path))
        
        return sorted(matches)
    
    def upload(self, local_path: str, remote_path: str, atomic: bool = False) -> bool:
        """
        Upload file or directory from local to remote.
        
        Args:
            local_path: Local file or directory path
            remote_path: Remote path relative to root
            atomic: If True, use atomic upload for directories (with UPLOADING marker)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            local_path_obj = Path(local_path)
            
            if local_path_obj.is_file():
                # Upload single file
                dest_path = self._get_full_path(remote_path)
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_path, dest_path)
                logging.info(f"Uploaded file {local_path} to {dest_path}")
                return True
            elif local_path_obj.is_dir():
                # Upload directory with optional atomic mode
                dest_path = self._get_full_path(remote_path)
                
                # If source and dest are the same, skip
                if local_path_obj.resolve() == dest_path.resolve():
                    logging.debug(f"Source and destination are the same, skipping: {local_path}")
                    return True
                
                if atomic:
                    # Atomic upload: create UPLOADING marker, upload, then remove marker
                    uploading_marker_path = dest_path / ".UPLOADING"
                    
                    # Step 1: Create UPLOADING marker
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.mkdir(parents=True, exist_ok=True)
                    
                    marker_content = {
                        "status": "uploading",
                        "start_time": time.time(),
                        "source_path": str(local_path_obj),
                        "pid": os.getpid()
                    }
                    
                    try:
                        with open(uploading_marker_path, "w") as f:
                            json.dump(marker_content, f)
                        logging.info(f"Created UPLOADING marker at {uploading_marker_path}")
                    except Exception as e:
                        logging.error(f"Failed to create UPLOADING marker: {e}")
                        return False
                    
                    # Step 2: Copy directory contents
                    try:
                        # Remove existing contents (except UPLOADING marker)
                        for item in dest_path.iterdir():
                            if item.name != ".UPLOADING":
                                if item.is_dir():
                                    shutil.rmtree(item)
                                else:
                                    item.unlink()
                        
                        # Copy all contents from source
                        for item in local_path_obj.iterdir():
                            dest_item = dest_path / item.name
                            if item.is_dir():
                                shutil.copytree(item, dest_item)
                            else:
                                shutil.copy2(item, dest_item)
                    except Exception as e:
                        logging.error(f"Failed to copy directory contents: {e}")
                        # Leave UPLOADING marker to indicate failed upload
                        return False
                    
                    # Step 3: Remove UPLOADING marker
                    try:
                        uploading_marker_path.unlink()
                        logging.info(f"Removed UPLOADING marker, directory ready: {dest_path}")
                    except Exception as e:
                        logging.error(f"Failed to remove UPLOADING marker: {e}")
                        return False
                    
                    logging.info(f"Successfully uploaded directory atomically: {local_path} -> {dest_path}")
                    return True
                    
                else:
                    # Non-atomic upload (original behavior)
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    # Copy directory
                    if dest_path.exists():
                        shutil.rmtree(dest_path)
                    shutil.copytree(local_path_obj, dest_path)
                    
                    logging.info(f"Uploaded directory {local_path} to {dest_path}")
                    return True
            else:
                logging.error(f"Local path {local_path} is neither a file nor a directory")
                return False
                
        except Exception as e:
            logging.error(f"Error uploading {local_path} to {remote_path}: {e}")
            return False
    
    def is_directory_ready(self, remote_path: str) -> bool:
        """
        Check if a directory is ready for reading (no UPLOADING marker).
        
        Args:
            remote_path: Remote directory path to check
            
        Returns:
            True if directory is ready, False if upload in progress
        """
        full_path = self._get_full_path(remote_path)
        uploading_marker = full_path / ".UPLOADING"
        return not uploading_marker.exists()
    
    def wait_for_directory_ready(self, remote_path: str, timeout: int = 600, poll_interval: int = 5) -> bool:
        """
        Wait for a directory to be ready (UPLOADING marker removed).
        
        Args:
            remote_path: Remote directory path to check
            timeout: Maximum time to wait in seconds
            poll_interval: How often to check in seconds
            
        Returns:
            True if directory is ready, False if timeout
        """
        full_path = self._get_full_path(remote_path)
        uploading_marker = full_path / ".UPLOADING"
        start_time = time.time()
        
        logging.info(f"Waiting for directory to be ready: {full_path}")
        
        while time.time() - start_time < timeout:
            if not uploading_marker.exists():
                logging.info(f"Directory is ready: {full_path}")
                return True
            
            # Check marker content for debugging
            try:
                with open(uploading_marker, "r") as f:
                    marker_data = json.load(f)
                    elapsed = time.time() - marker_data.get("start_time", 0)
                    logging.debug(f"Upload in progress for {elapsed:.1f}s by PID {marker_data.get('pid')}")
            except:
                pass
            
            time.sleep(poll_interval)
        
        logging.error(f"Timeout waiting for directory ready after {timeout} seconds: {full_path}")
        return False
    
    def download(self, remote_path: str, local_path: str, check_ready: bool = False) -> bool:
        """
        Download file or directory from remote to local.
        
        Args:
            remote_path: Remote path relative to root
            local_path: Local file or directory path
            check_ready: If True, wait for directory to be ready before downloading
            
        Returns:
            True if successful, False otherwise
        """
        try:
            source_path = self._get_full_path(remote_path)
            local_path_obj = Path(local_path)
            
            if not source_path.exists():
                logging.error(f"Source path does not exist: {source_path}")
                return False
            
            if source_path.is_file():
                # Download single file
                local_path_obj.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, local_path_obj)
                logging.info(f"Downloaded file {source_path} to {local_path}")
                return True
            elif source_path.is_dir():
                # Download directory
                # If check_ready is True, wait for directory to be ready
                if check_ready:
                    if not self.wait_for_directory_ready(remote_path):
                        logging.error(f"Directory not ready or timeout: {source_path}")
                        return False
                
                # If source and dest are the same, skip
                if source_path.resolve() == local_path_obj.resolve():
                    logging.debug(f"Source and destination are the same, skipping: {local_path}")
                    return True
                
                # Create local directory and copy
                local_path_obj.parent.mkdir(parents=True, exist_ok=True)
                
                if local_path_obj.exists():
                    shutil.rmtree(local_path_obj)
                shutil.copytree(source_path, local_path_obj)
                
                logging.info(f"Downloaded directory {source_path} to {local_path}")
                return True
            else:
                logging.error(f"Source path {source_path} is neither a file nor a directory")
                return False
                
        except Exception as e:
            logging.error(f"Error downloading {remote_path} to {local_path}: {e}")
            return False
    
    def create_marker(self, path: str, content: Optional[Dict] = None) -> None:
        """Create a marker file."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        if content:
            with open(full_path, "w") as f:
                json.dump(content, f, indent=2)
        else:
            full_path.touch()
    
    def atomic_write(self, data: Any, path: str, format: str = "torch") -> None:
        """Atomically write data using temp file and rename."""
        full_path = self._get_full_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create temp file with unique suffix
        temp_path = full_path.with_suffix(f"{full_path.suffix}.tmp.{os.getpid()}")
        
        try:
            # Write to temp file
            if format == "torch":
                torch.save(data, temp_path)
            elif format == "json":
                with open(temp_path, "w") as f:
                    json.dump(data, f, indent=2)
            elif format == "text":
                with open(temp_path, "w") as f:
                    f.write(str(data))
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            # Atomic rename
            os.rename(temp_path, full_path)
            
        except Exception:
            # Clean up temp file on error
            if temp_path.exists():
                temp_path.unlink()
            raise
    
    def get_metadata(self, path: str) -> Optional[Dict]:
        """Get file metadata."""
        full_path = self._get_full_path(path)
        
        if not full_path.exists():
            return None
        
        stat = full_path.stat()
        return {
            "size": stat.st_size,
            "modified_time": stat.st_mtime,
            "created_time": stat.st_ctime,
            "is_file": full_path.is_file(),
            "is_dir": full_path.is_dir(),
        }
    
    def cleanup_old_files(self, prefix: str, pattern: str, keep_count: int) -> None:
        """Clean up old files, keeping only the most recent."""
        prefix_path = self._get_full_path(prefix)
        
        if not prefix_path.exists():
            return
        
        # Find all matching files with metadata
        files_with_time = []
        for match in prefix_path.glob(pattern):
            if match.is_file():
                mtime = match.stat().st_mtime
                files_with_time.append((mtime, match))
        
        # Sort by modification time (newest first)
        files_with_time.sort(reverse=True, key=lambda x: x[0])
        
        # Delete old files
        for _, file_path in files_with_time[keep_count:]:
            try:
                file_path.unlink()
                logging.info(f"Cleaned up old file: {file_path}")
            except Exception as e:
                logging.warning(f"Failed to delete {file_path}: {e}")
