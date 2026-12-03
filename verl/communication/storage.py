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
Storage factory for Verl-GUI.

This factory creates the appropriate storage backend based on configuration
and provides a unified interface for atomic operations.
"""

import logging
from typing import Any, Dict, List, Optional


class Storage:
    """
    Storage factory that creates appropriate backend and delegates operations.
    
    Based on backend_type, creates either AzureStorageBackend or FilesystemStorageBackend
    and delegates all atomic operations to the selected backend.
    """
    
    def __init__(self, backend_type: str, config: dict):
        """
        Initialize storage with appropriate backend.
        
        Args:
            backend_type: "azure" or "filesystem"
            config: Backend-specific configuration
        """
        self.backend_type = backend_type
        self.config = config
        
        if backend_type == "azure":
            from .azure_storage_backend import AzureStorageBackend, AzureStorageConfig
            azure_config = AzureStorageConfig(**config)
            self._backend = AzureStorageBackend(azure_config)
        elif backend_type == "filesystem":
            from .filesystem_storage_backend import FilesystemStorageBackend
            # For filesystem, expect path in config
            path = config.get("path", "/mnt/data")
            self._backend = FilesystemStorageBackend(path)
        else:
            raise ValueError(f"Unknown storage backend: {backend_type}")
        
        logging.info(f"Storage initialized with {backend_type} backend")
    
    def save(self, data: Any, path: str, format: str = "torch") -> None:
        """Save data to storage."""
        return self._backend.save(data, path, format)
    
    def load(self, path: str, format: str = "torch") -> Any:
        """Load data from storage."""
        return self._backend.load(path, format)
    
    def exists(self, path: str) -> bool:
        """Check if path exists in storage."""
        return self._backend.exists(path)
    
    def delete(self, path: str) -> None:
        """Delete file or directory from storage."""
        return self._backend.delete(path)
    
    def list(self, prefix: str, pattern: str = "*") -> List[str]:
        """List files matching pattern under prefix."""
        return self._backend.list(prefix, pattern)
    
    def upload(self, local_path: str, remote_path: str) -> bool:
        """Upload file or directory from local to remote storage."""
        return self._backend.upload(local_path, remote_path)
    
    def download(self, remote_path: str, local_path: str) -> bool:
        """Download file or directory from remote to local storage."""
        return self._backend.download(remote_path, local_path)
    
    @property
    def backend(self):
        """Get the underlying storage backend instance."""
        return self._backend