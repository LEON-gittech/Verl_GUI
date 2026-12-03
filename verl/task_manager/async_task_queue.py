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
Async task queue for trainer-rollout communication.
Maintains a sliding window of pending requests with configurable size.
"""

import logging
from typing import Optional, Tuple, Set, Dict, Any

logger = logging.getLogger(__name__)


class AsyncTaskQueue:
    """
    Manages async task queue with FIFO ordering guarantee.

    Key Invariants:
    - Queue size maintained at config.async_queue_size
    - Responses processed in strict FIFO order
    - batch_id = global_step (1:1 mapping)
    """

    def __init__(self, queue_size: int = 2, global_step: int = 0):
        """
        Initialize async task queue.

        Args:
            queue_size: Maximum concurrent pending requests
            global_step: Current training step (for recovery)
        """
        if queue_size < 1:
            raise ValueError(f"queue_size must be >= 1, got {queue_size}")

        self.queue_size = queue_size
        self.global_step = global_step

        # Derived state (computed from global_step)
        self.next_batch_id = global_step + 1      # Next batch ID to publish (= next global_step)
        self.next_response_id = global_step + 1   # Next expected response ID (FIFO)
        self.pending_requests: Set[int] = set()   # Currently pending batch IDs

        logger.info(f"AsyncTaskQueue initialized: queue_size={queue_size}, global_step={global_step}")

    def can_publish(self) -> bool:
        """Check if queue has space for new request."""
        return len(self.pending_requests) < self.queue_size

    def get_next_batch_id(self) -> int:
        """Get next batch ID for publishing."""
        return self.next_batch_id

    def mark_published(self, batch_id: int):
        """Mark request as published and pending."""
        if batch_id != self.next_batch_id:
            raise ValueError(
                f"Expected to publish batch_id={self.next_batch_id}, got {batch_id}"
            )

        self.pending_requests.add(batch_id)
        self.next_batch_id += 1
        logger.debug(f"Request {batch_id} marked as pending (queue size: {len(self.pending_requests)})")

    def poll_next_response(self, storage, path_builder=None) -> Optional[Tuple[int, Any]]:
        """
        Poll for next response in FIFO order.

        Args:
            storage: Storage backend to check for response files
            path_builder: Callable that builds full path from filename.
                         If None, uses relative path "batch/response_{id}.pt" (legacy behavior)

        Returns:
            (batch_id, response_data) if next response ready, else None
        """
        # Build response path using provided path_builder or legacy relative path
        if path_builder is not None:
            response_path = path_builder(f"response_{self.next_response_id}.pt")
        else:
            # Legacy behavior: relative path (for backward compatibility)
            response_path = f"batch/response_{self.next_response_id}.pt"

        if not storage.exists(response_path):
            return None

        # Load response
        try:
            response_data = storage.load(response_path, "torch")
            batch_id = self.next_response_id

            # Update state
            if batch_id in self.pending_requests:
                self.pending_requests.remove(batch_id)
            self.next_response_id += 1

            logger.info(f"Loaded response_{batch_id}.pt (remaining pending: {len(self.pending_requests)})")
            return (batch_id, response_data)

        except Exception as e:
            logger.error(f"Failed to load response_{self.next_response_id}.pt: {e}")
            return None

    def update_global_step(self, new_step: int):
        """
        Update global step after training completes.

        NOTE: In accumulation mode, global_step may jump ahead (e.g., 2 -> 7)
        when multiple batches are merged. We should NOT update next_response_id
        here because it tracks which response file to poll next (incremented
        in poll_next_response), not the training step.

        Args:
            new_step: New global step value
        """
        old_step = self.global_step
        self.global_step = new_step
        # DO NOT update next_response_id here - it's managed by poll_next_response()
        # In accumulation mode, global_step can jump but response files are sequential
        logger.debug(f"Updated global_step: {old_step} -> {new_step} (next_response_id remains {self.next_response_id})")

    def get_state(self) -> Dict[str, Any]:
        """Get queue state for debugging/monitoring."""
        return {
            "queue_size": self.queue_size,
            "global_step": self.global_step,
            "next_batch_id": self.next_batch_id,
            "next_response_id": self.next_response_id,
            "pending_requests": sorted(self.pending_requests),
            "num_pending": len(self.pending_requests),
            "queue_utilization": len(self.pending_requests) / self.queue_size,
        }
