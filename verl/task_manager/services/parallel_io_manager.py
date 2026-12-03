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
Parallel I/O manager for rollout cluster operations.
Handles concurrent checkpoint downloads and response uploads.
"""

import logging
import time
from typing import Optional, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, Future

logger = logging.getLogger(__name__)


class ParallelIOManager:
    """
    Manages parallel I/O operations for rollout cluster.

    Key operations:
    1. Response upload (rollout → storage)
    2. Checkpoint download (storage → rollout)

    These operations are independent and can run in parallel.
    """

    def __init__(self, max_workers: int = 2):
        """
        Initialize parallel I/O manager.

        Args:
            max_workers: Maximum concurrent I/O threads (default: 2)
        """
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ParallelIO")
        self._response_upload_future: Optional[Future] = None
        self._checkpoint_download_future: Optional[Future] = None
        logger.info(f"ParallelIOManager initialized with {max_workers} workers")

    def upload_response_async(
        self,
        storage,
        response_path: str,
        response_data: Any
    ) -> Future:
        """
        Upload response asynchronously.

        Args:
            storage: Storage backend
            response_path: Path to save response
            response_data: Response data to upload

        Returns:
            Future object for tracking upload progress
        """
        def _upload():
            start = time.time()
            logger.info(f"[Parallel Upload] Starting: {response_path}")

            # Delete old response if exists
            if storage.exists(response_path):
                storage.delete(response_path)

            # Upload new response
            storage.save(response_data, response_path, "torch")

            elapsed = time.time() - start
            logger.info(f"[Parallel Upload] Completed: {response_path} ({elapsed:.2f}s)")
            return True

        self._response_upload_future = self.executor.submit(_upload)
        return self._response_upload_future

    def download_checkpoint_async(
        self,
        checkpoint_manager,
        expected_step: Optional[int] = None
    ) -> Future:
        """
        Download and load checkpoint asynchronously.

        Args:
            checkpoint_manager: CheckpointManager instance
            expected_step: Expected checkpoint step (for validation)

        Returns:
            Future object for tracking download progress
        """
        def _download():
            start = time.time()
            logger.info(f"[Parallel Download] Checking for new checkpoint...")

            # Check and load new checkpoint
            success = checkpoint_manager.check_and_load_new_checkpoint()

            elapsed = time.time() - start
            if success:
                logger.info(f"[Parallel Download] Loaded new checkpoint ({elapsed:.2f}s)")
            else:
                logger.debug(f"[Parallel Download] No new checkpoint ({elapsed:.2f}s)")

            return success

        self._checkpoint_download_future = self.executor.submit(_download)
        return self._checkpoint_download_future

    def execute_parallel_io(
        self,
        storage,
        response_path: str,
        response_data: Any,
        checkpoint_manager,
        skip_checkpoint_download: bool = False
    ) -> Tuple[bool, bool]:
        """
        Execute response upload and checkpoint download in parallel.

        Args:
            storage: Storage backend
            response_path: Path to save response
            response_data: Response data to upload
            checkpoint_manager: CheckpointManager instance
            skip_checkpoint_download: Skip checkpoint download (for last iteration)

        Returns:
            (upload_success, checkpoint_loaded)
        """
        start = time.time()
        logger.info("=" * 60)
        logger.info("STARTING PARALLEL I/O OPERATIONS")
        logger.info("=" * 60)

        # Start both operations in parallel
        upload_future = self.upload_response_async(storage, response_path, response_data)

        if not skip_checkpoint_download:
            download_future = self.download_checkpoint_async(checkpoint_manager)
        else:
            download_future = None
            logger.info("[Parallel Download] Skipped (not needed)")

        # Wait for both to complete
        upload_success = upload_future.result()
        checkpoint_loaded = download_future.result() if download_future else False

        elapsed = time.time() - start
        logger.info("=" * 60)
        logger.info(f"PARALLEL I/O COMPLETED ({elapsed:.2f}s)")
        logger.info(f"  Upload: {'✓' if upload_success else '✗'}")
        logger.info(f"  Checkpoint: {'✓ Loaded' if checkpoint_loaded else '- No update'}")
        logger.info("=" * 60)

        return (upload_success, checkpoint_loaded)

    def wait_for_pending_operations(self):
        """Wait for any pending operations to complete."""
        if self._response_upload_future and not self._response_upload_future.done():
            logger.info("Waiting for pending response upload...")
            self._response_upload_future.result()

        if self._checkpoint_download_future and not self._checkpoint_download_future.done():
            logger.info("Waiting for pending checkpoint download...")
            self._checkpoint_download_future.result()

    def shutdown(self):
        """Shutdown the executor and wait for pending operations."""
        logger.info("Shutting down ParallelIOManager...")
        self.wait_for_pending_operations()
        self.executor.shutdown(wait=True)
        logger.info("ParallelIOManager shutdown complete")
