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

import logging
import re
import time
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ray
import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.communication.storage import Storage
from verl.task_manager.async_task_queue import AsyncTaskQueue
from verl.trainer.config import PPOConfig
from verl.utils.py_functional import get_hostname_and_ip
from verl.utils.osworld import OSWorldTaskConfigDataset, collate_fn
from verl.utils.gpu_memory_manager import GPUMemoryManager

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - TrainerTaskManager - %(message)s")


@dataclass
class AccumulationResult:
    """Result of batch accumulation for training."""
    should_train: bool              # True if threshold reached
    merged_batch: Optional[Any]     # Merged batch if training
    step_override: Optional[int]    # global_step to set before training
    is_empty: bool = False          # True if all tasks filtered (duplicates/solved)


class TrainerTaskManager:
    """
    The TaskManager for the Trainer Cluster. It orchestrates the training
    workflow by generating and publishing input batches, and then consuming
    the reward-augmented batches returned by the Rollout cluster.
    """

    def __init__(self, config: PPOConfig, trainer_actor):
        """
        Initializes the TrainerTaskManager.
        """
        self.config = config
        self.trainer_actor = trainer_actor
        # Use Storage factory for unified storage operations
        backend_config = {}
        if config.storage.backend == "azure":
            backend_config = config.storage.azure.__dict__ if hasattr(config.storage.azure, '__dict__') else config.storage.azure
        elif config.storage.backend == "filesystem":
            backend_config = {"path": config.storage.filesystem.path}
        
        self.storage = Storage(config.storage.backend, backend_config)

        # --- State Tracking ---
        self.hostname, self.ip_address = get_hostname_and_ip()
        # Tracks whether the current TaskManager instance has an outstanding request.
        # NOTE: This flag is *instance-local*. After a crash/restart the flag resets,
        # but the request/response files may still be present on disk. Therefore the
        # logic that consumes responses must **not** rely solely on this flag.
        self.request_inflight = False

        # Batch accumulation state (for sync mode + reconstruction)
        # Used to accumulate batches until enough valid groups are collected
        self.accumulated_batches: List = []  # List of DataProto batches
        self.accumulated_step_numbers: List[int] = []  # Corresponding step numbers
        self.accumulated_valid_groups: int = 0  # Total valid groups across accumulated batches

        # Leftover batch state (excess groups from previous training step)
        # When accumulated_valid_groups > threshold, excess groups are kept for next step
        self.leftover_batch = None  # DataProto with excess valid groups
        self.leftover_valid_groups: int = 0  # Count of valid groups in leftover
        self.leftover_step: int = 0  # Step number associated with leftover batch

        # Track unique task_ids across accumulated batches to prevent double-counting
        self.accumulated_task_ids: set = set()

        # --- Solved Task Filtering (Curriculum Learning) ---
        # Tasks where ALL rollouts succeeded will be filtered from future batches
        self.solved_task_ids: set = set()
        self.filter_solved_tasks = getattr(config.algorithm, 'filter_solved_tasks', True)
        self.solved_task_threshold = getattr(config.algorithm, 'solved_task_threshold', 0.9)
        if self.filter_solved_tasks:
            logging.info(f"Task filtering ENABLED: tasks with all rollouts >= {self.solved_task_threshold} will be excluded at epoch boundaries")
        else:
            logging.info("Task filtering DISABLED: all tasks will be used regardless of success")

        # Epoch tracking for epoch-based filtering
        self.current_epoch = 0

        logging.info(f"TrainerTaskManager running on {self.hostname} ({self.ip_address})")

        # --- FSDP Checkpoint Downloaders (for Azure backend) ---
        self.fsdp_downloaders = []
        if config.storage.backend == "azure":
            self._init_fsdp_downloaders()

        # --- Async Queue Initialization ---
        # Initialize async queue if enabled
        # Use getattr for safety in case attributes are not initialized
        enable_separate_cluster = getattr(self.config.algorithm, 'enable_separate_cluster', True)
        enable_async_queue = getattr(self.config.algorithm, 'enable_async_queue', False)
        self.async_queue_enabled = enable_separate_cluster and enable_async_queue

        if self.async_queue_enabled:
            from verl.task_manager.async_task_queue import AsyncTaskQueue
            self.task_queue = AsyncTaskQueue(
                queue_size=self.config.algorithm.async_queue_size
            )
            logging.info(f"Async queue ENABLED: size={self.config.algorithm.async_queue_size}")
        else:
            self.task_queue = None
            logging.info("Async queue DISABLED: using synchronous task exchange")

        # --- Data Loading (moved from AsyncRayPPOTrainer) ---
        # Only create dataloader for normal RL mode (SFT mode handled by SFTTrainer)
        sft_only = getattr(config.algorithm, 'sft_only_mode', False)

        if not sft_only:
            # Normal mode: create task dataloader
            self._create_dataloader()
            logging.info("Data loader initialized successfully.")

            # Check if overfit mode is enabled
            if getattr(config.task_manager, 'overfit', False):
                logging.warning("=" * 80)
                logging.warning("OVERFIT MODE ENABLED: Training will repeatedly use the same initial batch")
                logging.warning("This mode is intended for debugging and overfitting experiments")
                logging.warning("=" * 80)

        # Initialize dataloader iterator tracking
        self.current_dataloader_iter = None

        # Cache for overfit mode (stores initial batch for repeated training)
        self.initial_batch_cache = None

        # --- Initialization ---
        self._connect_to_trainer_actor()

        # --- SFT-only mode: Skip all RL-specific initialization ---
        sft_only = getattr(config.algorithm, 'sft_only_mode', False)

        if not sft_only:
            # Normal RL mode: Full initialization
            # --- Recovery from checkpoint ---
            self._recover_from_checkpoint()

            # --- GPU Memory Management ---
            self.gpu_memory_manager = GPUMemoryManager(
                trainer_actor=self.trainer_actor,
                poll_interval=getattr(self.config.task_manager, 'gpu_poll_interval', 5.0),
                memory_threshold=getattr(self.config.task_manager, 'gpu_memory_threshold', 10.0),
                timeout=getattr(self.config.task_manager, 'gpu_management_timeout', 300.0)
            )
            logging.info("GPU Memory Management initialized")

            self.gpu_management_thread = None

            # --- Enter training cycle based on current state ---
            # Note: GPU preparation (Phase 1) already done in trainer_cluster_entry.py
            # before model initialization, so we go directly to Phase 2
            self._enter_training_cycle()
            # Track if we're processing the initial response (no GPU management needed)
            # Only true if we found response.pt at startup (State A)
            self.processing_initial_response = (self.initial_state == "has_response")
        else:
            # SFT-only mode: Skip all RL coordination logic
            logging.info("SFT-only mode: skipping checkpoint recovery, GPU management, and training cycle initialization")

        logging.info("TrainerTaskManager initialized successfully.")

    def _enter_training_cycle(self) -> None:
        """
        Enter the training cycle intelligently based on current state.
        Handles async queue initialization if enabled.

        Note: This is Phase 2. Phase 1 (GPU preparation) was done in trainer_cluster_entry.py

        Recovery Logic (Simplified):
        - global_step from checkpoint (already set in _recover_from_checkpoint)
        - AsyncTaskQueue initialized with global_step
        - Scan Azure for pending requests
        - Fill queue to maintain size
        - DataLoader already positioned correctly via loaded state
        """
        logging.info("=== Phase 2: Entering training cycle ===")

        if self.async_queue_enabled:
            # Get current global_step (from checkpoint recovery or 0 for fresh start)
            current_global_step = getattr(self.trainer_actor, 'global_step', 0)
            logging.info(f"Initializing async queue from global_step={current_global_step}")

            # Create task queue with recovered global_step
            # Note: self.task_queue was created in __init__, now we reinitialize with correct global_step
            self.task_queue = AsyncTaskQueue(
                queue_size=self.config.algorithm.async_queue_size,
                global_step=current_global_step
            )

            # Scan Azure for existing pending requests
            existing_requests = self._find_existing_requests()
            existing_responses = self._find_existing_responses()

            # Compute pending requests (requests without responses)
            pending_requests = [req_id for req_id in existing_requests if req_id not in existing_responses]

            logging.info(f"Found {len(existing_requests)} requests, {len(existing_responses)} responses")
            logging.info(f"Pending requests: {pending_requests}")

            # Validate pending requests are within valid window
            expected_min = current_global_step + 1
            expected_max = current_global_step + self.task_queue.queue_size

            valid_pending = [req_id for req_id in pending_requests
                           if expected_min <= req_id <= expected_max]
            invalid_pending = [req_id for req_id in pending_requests
                             if req_id < expected_min or req_id > expected_max]

            if invalid_pending:
                logging.warning(f"Found invalid pending requests {invalid_pending} (outside window [{expected_min}, {expected_max}])")
                # Clean up invalid requests
                for req_id in invalid_pending:
                    try:
                        request_path = self.config.storage.get_batch_path(f"request_{req_id}.pt")
                        self.storage.delete(request_path)
                        logging.info(f"Deleted invalid request_{req_id}.pt")
                    except Exception as e:
                        logging.warning(f"Failed to delete request_{req_id}.pt: {e}")

            # Update queue with valid pending requests
            self.task_queue.pending_requests = set(valid_pending)

            # CRITICAL: Update next_batch_id based on existing pending requests
            # Without this, get_next_batch_id() would return IDs that already exist
            if valid_pending:
                self.task_queue.next_batch_id = max(valid_pending) + 1
                logging.info(f"Set next_batch_id to {self.task_queue.next_batch_id} (after max pending request)")

            # CRITICAL: Update next_response_id based on existing responses
            # Without this, poll_next_response() would skip existing responses
            if existing_responses:
                self.task_queue.next_response_id = min(existing_responses)
                logging.info(f"Set next_response_id to {self.task_queue.next_response_id} (min existing response)")

            # Fill queue to maintain size
            while len(self.task_queue.pending_requests) < self.task_queue.queue_size:
                batch_id = self.task_queue.get_next_batch_id()
                batch_data = self._get_next_task_batch()

                request_path = self.config.storage.get_batch_path(f"request_{batch_id}.pt")
                self.storage.save(batch_data, request_path, "torch")
                self.task_queue.mark_published(batch_id)

                logging.info(f"Published request_{batch_id}.pt to fill queue")

            # Determine initial state
            if existing_responses:
                logging.info(f"State: Found responses - will process them first")
                self.initial_state = "has_response"
            else:
                logging.info(f"State: Waiting for responses")
                self._enter_waiting_state()
                self.initial_state = "waiting_response"

            logging.info(f"Async queue initialized: {self.task_queue.get_state()}")

        else:
            # Original synchronous logic
            has_response = self.storage.exists(self.config.storage.get_batch_path("response.pt"))
            has_request = self.storage.exists(self.config.storage.get_batch_path("request.pt"))

            if has_response:
                logging.info("State A: Found existing response.pt - will process it first")
                logging.info("Parameters remain on GPU for immediate training")
                # CRITICAL: Skip one batch in dataloader to avoid reprocessing the same tasks
                # The response.pt came from a request that consumed a batch before the crash.
                # Without this skip, after training, _publish_new_task_batch would return
                # the SAME batch that's already in response.pt (causing duplicate work).
                logging.info("State A: Advancing dataloader by 1 to skip already-processed batch")
                _ = self._get_next_task_batch()  # Discard - this batch is already in response.pt
                self.initial_state = "has_response"
            elif has_request:
                logging.info("State B: Found existing request.pt - entering wait state")
                # CRITICAL: Skip one batch in dataloader to avoid reprocessing the same tasks
                # The existing request.pt was created by consuming a batch from the dataloader
                # before the crash. Without this skip, after training completes, the next
                # _publish_new_task_batch would return the SAME batch (causing duplicate work).
                logging.info("State B: Advancing dataloader by 1 to skip already-published batch")
                _ = self._get_next_task_batch()  # Discard - this batch is already in request.pt
                self._enter_waiting_state()
                self.initial_state = "waiting_response"
            else:
                logging.info("State C: No request or response - creating initial request")
                self._publish_new_task_batch()
                self._enter_waiting_state()
                self.initial_state = "fresh_start"

        logging.info(f"Entered training cycle with initial state: {self.initial_state}")
    
    def _enter_waiting_state(self) -> None:
        """
        Enter waiting state when request.pt exists but no response.pt.
        Offloads parameters to CPU.
        """
        logging.info("Entering waiting state for existing request...")
        
        # Offload all model parameters to CPU through GPUMemoryManager to maintain state consistency
        self.gpu_memory_manager.offload_parameters_to_cpu()
        
        # Mark that we have a request in flight
        self.request_inflight = True
    
    def _create_dataloader(self) -> None:
        """
        Create the training dataloader. This logic was moved from AsyncRayPPOTrainer
        to centralize data loading on the entry node.

        Note: solved_task_ids exclusion is applied later in _load_dataloader_state()
        after recovering from checkpoint.
        """
        self.train_dataset = OSWorldTaskConfigDataset(
            data_path=self.config.data.train_files,
            examples_dir=self.config.data.examples_dir,
        )

        # Use sampler for better checkpoint resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.seed)
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        # Choose batch size based on cluster mode
        if self.config.algorithm.enable_separate_cluster:
            dataloader_batch_size = self.config.worker.actor.global_batch_size
            logging.info(f"Separate cluster mode: using global_batch_size={dataloader_batch_size} for dataloader")
        else:
            dataloader_batch_size = self.config.data.rollout_batch_size
            logging.info(f"Colocated mode: using rollout_batch_size={dataloader_batch_size} for dataloader")

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=dataloader_batch_size,
            sampler=sampler,
            num_workers=8,
            persistent_workers=False,  # Recreate workers on iterator reset to apply exclusions
            collate_fn=collate_fn,
            pin_memory=False,
            drop_last=True,
        )

        logging.info(f"Size of train dataloader: {len(self.train_dataloader)}")

    def _rebuild_dataloader_for_epoch(self) -> None:
        """
        Rebuild dataloader at epoch boundary after applying exclusions.

        This is called when there are pending exclusions to apply. It creates
        a new sampler with a different seed based on the current epoch to ensure
        different shuffling order each epoch.
        """
        if self.config.data.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.config.data.seed + self.current_epoch)
            sampler = RandomSampler(data_source=self.train_dataset, generator=generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        batch_size = self.train_dataloader.batch_size
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=8,
            persistent_workers=False,
            collate_fn=collate_fn,
            pin_memory=False,
            drop_last=True,
        )
        self.current_dataloader_iter = iter(self.train_dataloader)
        logging.info(
            f"[TaskFilter] Dataloader rebuilt for epoch {self.current_epoch}: "
            f"{len(self.train_dataloader)} batches, {len(self.train_dataset)} active tasks"
        )

    def _init_fsdp_downloaders(self) -> None:
        """
        Initialize Ray actors for distributed FSDP checkpoint downloading.

        This solves the race condition issue where using dist.barrier() synchronization
        via FSDP workers causes downloads to appear successful but files don't actually
        appear on worker nodes. By using dedicated Ray actors with fsdp_downloader: 1,
        we ensure one downloader per trainer node with proper ray.get() coordination.
        """
        try:
            num_downloaders = self._get_num_fsdp_downloader_resources()
            if num_downloaders > 0:
                from verl.communication.fsdp_checkpoint_downloader import FSDPCheckpointDownloader
                self.fsdp_downloaders = [
                    FSDPCheckpointDownloader.options(
                        resources={"fsdp_downloader": 1}
                    ).remote(self.config)
                    for _ in range(num_downloaders)
                ]
                logging.info(f"Initialized {len(self.fsdp_downloaders)} FSDP checkpoint downloaders")

                # Log node info for debugging
                try:
                    node_infos = ray.get([d.get_node_info.remote() for d in self.fsdp_downloaders], timeout=30)
                    for info in node_infos:
                        logging.info(f"  - Downloader on {info['hostname']}: {info['download_dir']}")
                except Exception as e:
                    logging.warning(f"Failed to get node info from downloaders: {e}")
            else:
                logging.warning("No fsdp_downloader resources detected, FSDP checkpoint downloading disabled")

        except Exception as e:
            logging.warning(f"Failed to initialize FSDP downloaders: {e}")
            self.fsdp_downloaders = []

    def _get_num_fsdp_downloader_resources(self) -> int:
        """Get the number of fsdp_downloader resources available in the cluster."""
        try:
            available_resources = ray.available_resources()
            return int(available_resources.get("fsdp_downloader", 0))
        except Exception as e:
            logging.warning(f"Failed to get fsdp_downloader resources: {e}")
            return 0

    def _download_fsdp_to_all_nodes(self, checkpoint_name: str, timeout: int = 600) -> bool:
        """
        Download FSDP checkpoint to all trainer nodes in parallel using dedicated Ray actors.

        This replaces the broken approach of using dist.barrier() via FSDP workers, which
        causes race conditions where directories are created but files don't actually appear.

        Args:
            checkpoint_name: Name of checkpoint directory (e.g., "global_step_100")
            timeout: Timeout in seconds for the download operation

        Returns:
            bool: True if download succeeded on all nodes, False otherwise
        """
        if not self.fsdp_downloaders:
            logging.warning("No FSDP downloaders available, cannot download checkpoint")
            return False

        try:
            logging.info(f"Downloading FSDP checkpoint '{checkpoint_name}' to {len(self.fsdp_downloaders)} trainer nodes...")

            download_futures = [
                d.download_fsdp_checkpoint.remote(checkpoint_name)
                for d in self.fsdp_downloaders
            ]

            # ray.get() provides proper coordination (unlike dist.barrier())
            results = ray.get(download_futures, timeout=timeout)

            # All results should be paths to downloaded checkpoints
            successful_downloads = [r for r in results if r is not None]
            logging.info(f"Successfully downloaded '{checkpoint_name}' to {len(successful_downloads)}/{len(self.fsdp_downloaders)} trainer nodes")

            for path in successful_downloads:
                logging.info(f"  - Downloaded to: {path}")

            return len(successful_downloads) == len(self.fsdp_downloaders)

        except ray.exceptions.GetTimeoutError:
            logging.error(f"Timeout ({timeout}s) waiting for FSDP checkpoint download")
            return False
        except Exception as e:
            logging.error(f"Failed to download FSDP checkpoint to all nodes: {e}")
            return False

    def _find_existing_requests(self) -> List[int]:
        """Find all existing request files and extract batch IDs."""
        try:
            batch_files = self.storage.list(self.config.storage.get_batch_path(), "request_*.pt")
            batch_ids = []
            for file in batch_files:
                # Extract batch_id from "batch/request_123.pt"
                match = re.search(r'request_(\d+)\.pt', file)
                if match:
                    batch_ids.append(int(match.group(1)))
            return sorted(batch_ids)
        except Exception as e:
            logging.error(f"Failed to list existing requests: {e}")
            return []

    def _find_existing_responses(self) -> List[int]:
        """Find all existing response files and extract batch IDs."""
        try:
            batch_files = self.storage.list(self.config.storage.get_batch_path(), "response_*.pt")
            batch_ids = []
            for file in batch_files:
                match = re.search(r'response_(\d+)\.pt', file)
                if match:
                    batch_ids.append(int(match.group(1)))
            return sorted(batch_ids)
        except Exception as e:
            logging.error(f"Failed to list existing responses: {e}")
            return []

    def _initialize_async_queue(self):
        """Initialize async queue by publishing initial requests."""
        logging.info(f"Initializing async queue with {self.task_queue.queue_size} requests...")

        for i in range(self.task_queue.queue_size):
            batch_data = self._get_next_task_batch()
            batch_id = self.task_queue.get_next_batch_id()

            # Publish request
            request_path = self.config.storage.get_batch_path(f"request_{batch_id}.pt")
            self.storage.save(batch_data, request_path, "torch")
            self.task_queue.mark_published(batch_id)

            logging.info(f"Published initial request_{batch_id}.pt ({i+1}/{self.task_queue.queue_size})")

        logging.info(f"Async queue initialized: {self.task_queue.get_state()}")

    def _recover_from_checkpoint(self) -> None:
        """
        Recover global_step, model parameters, and dataloader state from checkpoints.
        For Azure backend: Entry node determines checkpoint version, broadcasts to all workers.
        For filesystem backend: Use existing checkpoint recovery.
        """
        try:
            latest_step = None
            recovered_from_local = False

            # If using Azure backend, entry node determines checkpoint version
            if self.config.storage.backend == "azure":
                local_checkpoint_dir = getattr(self.config.checkpoint, 'fsdp_recovery_dir', '/mnt/local_fsdp_checkpoints') if hasattr(self.config, 'checkpoint') else '/mnt/local_fsdp_checkpoints'
                logging.info(f"Checking for local FSDP checkpoints in: {local_checkpoint_dir}")

                # CRITICAL: Entry node determines checkpoint version FIRST
                # Only entry node has Azure access, so it must decide which checkpoint to use
                latest_step = self._determine_checkpoint_step_on_entry_node(local_checkpoint_dir)

                if latest_step == -1:
                    # Special case: Azure is empty, clean ALL local checkpoints and start fresh
                    logging.info("=" * 80)
                    logging.info("AZURE CHECKPOINT IS EMPTY - CLEANING ALL LOCAL CHECKPOINTS")
                    logging.info("=" * 80)
                    logging.info(f"Target directory: {local_checkpoint_dir}")

                    import ray
                    from verl.utils.checkpoint.fsdp_checkpoint_manager import cleanup_all_local_fsdp_checkpoints

                    # Create Ray remote function to execute cleanup on each training node
                    @ray.remote(resources={"fsdp_cleaner": 1})
                    def cleanup_node_checkpoints(fsdp_recovery_dir: str):
                        return cleanup_all_local_fsdp_checkpoints(fsdp_recovery_dir)

                    # Get all fsdp_cleaner resources in the cluster (one per node)
                    available_resources = ray.available_resources()
                    num_cleaners = int(available_resources.get("fsdp_cleaner", 0))

                    if num_cleaners == 0:
                        logging.warning("No fsdp_cleaner resources detected, skipping distributed cleanup")
                    else:
                        logging.info(f"Launching cleanup tasks on {num_cleaners} training nodes...")

                        # Launch cleanup task on each node
                        cleanup_futures = []
                        for _ in range(num_cleaners):
                            future = cleanup_node_checkpoints.remote(local_checkpoint_dir)
                            cleanup_futures.append(future)

                        # Wait for all cleanup tasks to complete
                        cleanup_results = ray.get(cleanup_futures)

                        # Aggregate and report results
                        total_cleaned = 0
                        successful_nodes = []
                        failed_nodes = []

                        for result in cleanup_results:
                            if result["success"]:
                                total_cleaned += result["cleaned_count"]
                                successful_nodes.append(result["node"])
                            else:
                                failed_nodes.append((result["node"], result["error"]))

                        logging.info(f"Cleanup completed across {len(successful_nodes)} nodes:")
                        logging.info(f"  Total checkpoints removed: {total_cleaned}")
                        if failed_nodes:
                            logging.warning(f"  Failed nodes: {len(failed_nodes)}")
                            for node, error in failed_nodes:
                                logging.warning(f"    - {node}: {error}")

                    logging.info("Starting training from step 0")
                    logging.info("=" * 80)
                    # No checkpoint to load, latest_step remains -1

                elif latest_step is not None and latest_step >= 0:
                    logging.info(f"Entry node determined checkpoint step: {latest_step}")

                    # Now broadcast this decision to all workers for synchronized loading
                    if not hasattr(self.trainer_actor, 'actor_rollout_wg'):
                        raise RuntimeError("actor_rollout_wg not initialized in trainer - this is a critical error")

                    # Perform synchronized cleanup if needed (all nodes participate)
                    if hasattr(self.trainer_actor.actor_rollout_wg, 'cleanup_local_checkpoints_based_on_step'):
                        logging.info(f"Broadcasting cleanup decision: keep only checkpoints <= step {latest_step}")
                        self.trainer_actor.actor_rollout_wg.cleanup_local_checkpoints_based_on_step(
                            local_checkpoint_dir, latest_step
                        )

                    # Also trigger general cleanup of old checkpoints
                    if hasattr(self.trainer_actor.actor_rollout_wg, 'cleanup_old_local_checkpoints'):
                        max_keep = getattr(self.config.checkpoint, 'max_checkpoints_to_keep', 3)
                        logging.info(f"Triggering cleanup to keep only {max_keep} latest checkpoints")
                        self.trainer_actor.actor_rollout_wg.cleanup_old_local_checkpoints(max_keep)
                else:
                    logging.info("No checkpoint step determined by entry node")

                if latest_step is not None and latest_step >= 0:
                    recovered_from_local = True
                    logging.info(f"Using checkpoint at step {latest_step}")

                    # Load model parameters from local FSDP checkpoint
                    local_checkpoint_path = f"{local_checkpoint_dir}/global_step_{latest_step}"

                    # Check if checkpoint exists locally after cleanup
                    # Flag to track if we downloaded via dedicated downloaders
                    downloaded_from_azure = False

                    if not Path(local_checkpoint_path).exists():
                        logging.warning(f"Local checkpoint path {local_checkpoint_path} not found after cleanup")

                        # Try to download from Azure if upload_fsdp_to_azure is enabled
                        upload_fsdp = getattr(self.config.checkpoint, 'upload_fsdp_to_azure', False) if hasattr(self.config, 'checkpoint') else False
                        if upload_fsdp and self.config.storage.backend == "azure":
                            logging.info(f"Attempting to download FSDP checkpoint from Azure for step {latest_step}")

                            # NEW: Use dedicated FSDPCheckpointDownloader Ray actors
                            # This replaces the broken dist.barrier() approach that caused race conditions
                            checkpoint_name = f"global_step_{latest_step}"
                            if self._download_fsdp_to_all_nodes(checkpoint_name):
                                logging.info(f"Successfully downloaded FSDP checkpoint to all trainer nodes")
                                downloaded_from_azure = True
                                # Note: local_checkpoint_path stays the same, workers have it locally
                            else:
                                logging.error(f"Failed to download FSDP checkpoint from Azure for step {latest_step}")
                                recovered_from_local = False
                        else:
                            if not upload_fsdp:
                                logging.error(f"Cannot download: upload_fsdp_to_azure is disabled")
                            elif self.config.storage.backend != "azure":
                                logging.error(f"Cannot download: storage backend is not azure")
                            recovered_from_local = False

                    # Load checkpoint if it exists (either was there or just downloaded)
                    # IMPORTANT: When downloaded via dedicated downloaders, entry node can't see
                    # worker node storage, so we trust the download result instead of path check
                    if downloaded_from_azure or Path(local_checkpoint_path).exists():
                        logging.info(f"Loading FSDP checkpoint from {local_checkpoint_path}")

                        # Always load actor_rollout (required)
                        self.trainer_actor.actor_rollout_wg.load_local_checkpoint(local_checkpoint_path)
                        logging.info("Loaded actor_rollout checkpoint from local FSDP")

                        # Load critic if it exists
                        if hasattr(self.trainer_actor, 'use_critic') and self.trainer_actor.use_critic and hasattr(self.trainer_actor, 'critic_wg'):
                            self.trainer_actor.critic_wg.load_local_checkpoint(local_checkpoint_path)
                            logging.info("Loaded critic checkpoint from local FSDP")

                        # Load ref_policy if it exists
                        if hasattr(self.trainer_actor, 'use_reference_policy') and self.trainer_actor.use_reference_policy and hasattr(self.trainer_actor, 'ref_policy_wg'):
                            self.trainer_actor.ref_policy_wg.load_local_checkpoint(local_checkpoint_path)
                            logging.info("Loaded ref_policy checkpoint from local FSDP")
                    else:
                        logging.warning(f"Local checkpoint path {local_checkpoint_path} still not found after download attempt")
                        recovered_from_local = False
                else:
                    logging.info(f"No local FSDP checkpoints found in {local_checkpoint_dir}")
            
            # If no local checkpoint found (or using filesystem backend), check remote storage
            if latest_step is None:
                latest_step = self._get_latest_checkpoint_step()

            if latest_step is None or latest_step == 0 or latest_step == -1:
                logging.info("No existing checkpoints found, starting from global_step=0")
                return
            
            # Set the trainer's global_step to the recovered value
            self.trainer_actor.global_step = latest_step
            logging.info(f"Recovered global_step={latest_step} from checkpoint")
            
            # Load the dataloader state for perfect recovery
            if self._load_dataloader_state(latest_step):
                logging.info(f"Dataloader state recovered from step {latest_step}, ready to continue from batch {latest_step + 1}")
            else:
                # Fallback to manual skipping if state file doesn't exist (for backward compatibility)
                logging.warning(f"Dataloader state file not found for step {latest_step}, falling back to manual batch skipping")
                self._skip_dataloader_batches(latest_step)
            
        except Exception as e:
            logging.error(f"Failed to recover from checkpoint: {e}")
            # Continue without recovery rather than crash
            logging.warning("Continuing without checkpoint recovery")
    
    def _determine_checkpoint_step_on_entry_node(self, local_checkpoint_dir: str) -> Optional[int]:
        """
        Entry node determines which checkpoint version to use.
        Only entry node has Azure access, so it compares local vs Azure and decides.

        IMPORTANT: Trainer cluster can ONLY use FSDP checkpoints (sharded format).
        Merged checkpoints are for rollout cluster and cannot be used for training recovery.

        Returns:
            The checkpoint step that all nodes should use
        """
        from pathlib import Path

        # First check local FSDP checkpoints
        local_checkpoint_path = Path(local_checkpoint_dir)
        local_steps = []

        if local_checkpoint_path.exists():
            for path in local_checkpoint_path.glob("global_step_*"):
                # Note: SUCCESS marker check removed - dist.barrier() guarantees completion
                if path.is_dir():
                    try:
                        step = int(path.name.split("_")[-1])
                        local_steps.append(step)
                    except ValueError:
                        continue

        latest_local_step = max(local_steps) if local_steps else None
        logging.info(f"Entry node found local FSDP checkpoints: {local_steps}, latest: {latest_local_step}")

        # Check if FSDP checkpoints are uploaded to Azure
        upload_fsdp = getattr(self.config.checkpoint, 'upload_fsdp_to_azure', False) if hasattr(self.config, 'checkpoint') else False

        # Now check Azure FSDP checkpoints (only if upload_fsdp_to_azure is enabled)
        latest_azure_fsdp_step = None
        if upload_fsdp:
            try:
                # List all files under checkpoint/ directory
                checkpoint_files = self.storage.list(self.config.storage.get_checkpoint_path(), "*")

                if checkpoint_files:
                    import re
                    fsdp_steps = set()
                    for path in checkpoint_files:
                        # Extract step number from paths like: checkpoint/global_step_123/
                        # Use negative lookahead to exclude _merged checkpoints
                        match = re.search(r'global_step_(\d+)(?!_merged)', path)
                        if match:
                            step = int(match.group(1))
                            fsdp_steps.add(step)

                    if fsdp_steps:
                        latest_azure_fsdp_step = max(fsdp_steps)
                        logging.info(f"Entry node found Azure FSDP checkpoints: {sorted(fsdp_steps)}, latest: {latest_azure_fsdp_step}")
                else:
                    logging.info("Entry node found no FSDP checkpoints on Azure")

            except Exception as e:
                logging.warning(f"Entry node failed to check Azure FSDP checkpoints: {e}")
                # Continue with local checkpoints if Azure check fails
        else:
            logging.info("upload_fsdp_to_azure is disabled, skipping Azure FSDP checkpoint check")

        # Decision logic: Compare local FSDP vs Azure FSDP (ignore merged checkpoints)
        if latest_azure_fsdp_step is not None and latest_local_step is not None:
            if latest_local_step > latest_azure_fsdp_step:
                logging.warning(
                    f"Local FSDP checkpoint (step {latest_local_step}) is ahead of "
                    f"Azure FSDP checkpoint (step {latest_azure_fsdp_step}). "
                    f"Will use Azure version for consistency."
                )
                return latest_azure_fsdp_step
            else:
                # Local is not ahead, safe to use
                return latest_local_step
        elif latest_local_step is not None:
            # Only local exists, but Azure is empty
            if upload_fsdp:
                # Azure should have checkpoints but doesn't - Azure is source of truth
                logging.warning(
                    f"Local FSDP checkpoint exists (step {latest_local_step}) but "
                    f"Azure FSDP is empty. Azure is source of truth, will clean all local checkpoints "
                    f"and start training from step 0."
                )
                return -1  # Special signal: Azure empty, need full cleanup
            else:
                # upload_fsdp_to_azure is disabled, local is the only source
                logging.info(f"upload_fsdp_to_azure is disabled, using local checkpoint at step {latest_local_step}")
                return latest_local_step
        elif latest_azure_fsdp_step is not None:
            # Only Azure FSDP exists - will need to download
            logging.info(f"Local checkpoint is empty, but Azure has FSDP checkpoint at step {latest_azure_fsdp_step}")
            return latest_azure_fsdp_step
        else:
            # No FSDP checkpoints at all
            logging.info("No FSDP checkpoints found locally or on Azure")
            return None

    def _get_latest_checkpoint_step(self) -> Optional[int]:
        """
        Get the latest checkpoint step by listing checkpoint directories in storage.
        
        Returns:
            Optional[int]: Latest checkpoint step number, or None if no checkpoints exist
        """
        try:
            # List all files/directories under checkpoint/
            checkpoint_files = self.storage.list(self.config.storage.get_checkpoint_path(), "*")
            
            if not checkpoint_files:
                return None
            
            # Parse checkpoint steps from paths
            checkpoint_steps = set()
            for path in checkpoint_files:
                # Extract step number from paths like:
                # checkpoint/global_step_123/... or checkpoint/global_step_123_merged/...
                match = re.search(r'global_step_(\d+)(?:_merged)?', path)
                if match:
                    step = int(match.group(1))
                    checkpoint_steps.add(step)
            
            if not checkpoint_steps:
                return None
            
            latest = max(checkpoint_steps)
            logging.info(f"Found {len(checkpoint_steps)} checkpoints, latest: global_step_{latest}")
            return latest
            
        except Exception as e:
            logging.error(f"Failed to list checkpoints: {e}")
            return None
    
    def _get_latest_local_checkpoint_step(self, checkpoint_dir: str) -> Optional[int]:
        """Get the latest local FSDP checkpoint step"""
        checkpoint_path = Path(checkpoint_dir)
        if not checkpoint_path.exists():
            return None
        
        steps = []
        for path in checkpoint_path.glob("global_step_*"):
            # Note: SUCCESS marker check removed - dist.barrier() guarantees completion
            if path.is_dir():
                try:
                    step = int(path.name.split("_")[-1])
                    steps.append(step)
                except ValueError:
                    continue
        
        return max(steps) if steps else None
    
    def _skip_dataloader_batches(self, batches_to_skip: int) -> None:
        """
        Skip a specified number of batches in the dataloader.
        DEPRECATED: This method has bugs with epoch boundaries. Use dataloader state saving instead.
        Kept only for backward compatibility when state files don't exist.
        
        Args:
            batches_to_skip: Number of batches to skip
        """
        if batches_to_skip <= 0:
            return
        
        logging.info(f"[DEPRECATED] Skipping {batches_to_skip} batches manually (consider using dataloader state)")
        
        # Create a new iterator
        self.current_dataloader_iter = iter(self.train_dataloader)
        
        # Skip the specified number of batches
        remaining = batches_to_skip
        while remaining > 0:
            try:
                _ = next(self.current_dataloader_iter)
                remaining -= 1
                if (batches_to_skip - remaining) % 10 == 0 or remaining == 0:
                    logging.info(f"Skipped {batches_to_skip - remaining}/{batches_to_skip} batches")
            except StopIteration:
                logging.info(f"Epoch boundary reached, {remaining} batches left to skip, continuing in new epoch")
                # Reset iterator for new epoch and continue skipping
                self.current_dataloader_iter = iter(self.train_dataloader)

    # =========================================================================
    # Batch Accumulation Helper Methods (sync mode + reconstruction)
    # =========================================================================

    def _should_accumulate(self) -> bool:
        """Check if batch accumulation is enabled."""
        return getattr(self.config.algorithm, 'enable_batch_accumulation', False)

    def _get_accumulation_threshold(self) -> int:
        """
        Get threshold for valid groups.

        threshold = global_batch_size * batch_accumulation_threshold
        Default: 1.0 (valid groups must equal batch size)
        """
        global_batch_size = self.config.worker.actor.global_batch_size
        threshold_fraction = getattr(self.config.algorithm, 'batch_accumulation_threshold', 1.0)
        return int(global_batch_size * threshold_fraction)

    def _count_valid_groups(self, batch) -> tuple:
        """
        Count valid groups in a batch.

        A group is valid if:
        1. reward std >= 0.01, OR
        2. All traces failed AND expert_hashmap has trace for this task
           (will become valid after trace replacement)

        Returns:
            Tuple of (num_valid_groups, total_groups)
        """
        from verl.protocol import count_valid_groups
        # Get expert_hashmap from trainer for checking failed groups with expert traces
        expert_hashmap = getattr(self.trainer_actor, 'expert_hashmap', None)

        return count_valid_groups(
            batch, min_reward_std=0.01, expert_hashmap=expert_hashmap
        )

    def _clear_accumulation_state(self) -> None:
        """Reset batch accumulation state."""
        self.accumulated_batches = []
        self.accumulated_step_numbers = []
        self.accumulated_valid_groups = 0
        self.accumulated_task_ids = set()

    def _clear_leftover_state(self) -> None:
        """Reset leftover batch state (used for full reset scenarios)."""
        self.leftover_batch = None
        self.leftover_valid_groups = 0
        self.leftover_step = 0

    def _filter_tasks_for_accumulation(self, batch):
        """
        Filter out samples that should not be accumulated for training.

        Filters applied (in order):
        1. Invalid groups: task groups with >2 invalid traces (from rollout)
        2. Already accumulated: task_ids in current accumulation window
        3. Already solved: task_ids solved in previous batches

        Args:
            batch: DataProto batch to filter

        Returns:
            Tuple of (filtered_batch, new_task_ids_set)
            - filtered_batch: DataProto with filtered tasks removed (None if all filtered)
            - new_task_ids_set: Set of task_ids in the filtered batch
        """
        import numpy as np
        from verl.protocol import _slice_data_proto

        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        if not task_ids:
            return batch, set()

        task_ids_array = np.array(task_ids)
        unique_task_ids = set(task_ids)
        original_count = len(task_ids)

        # === Filter 1: Invalid groups (>2 invalid traces per task) ===
        # Stored in meta_info (batch-level metadata), not non_tensor_batch
        invalid_group_task_ids = batch.meta_info.get("invalid_group_task_ids", []) if batch.meta_info else []
        invalid_group_set = set(invalid_group_task_ids) if invalid_group_task_ids else set()

        # === Filter 2 & 3: Accumulated + Solved ===
        accumulated_set = self.accumulated_task_ids
        solved_set = self.solved_task_ids

        # Combine all filters
        tasks_to_filter = (unique_task_ids & invalid_group_set) | \
                          (unique_task_ids & accumulated_set) | \
                          (unique_task_ids & solved_set)

        new_task_ids = unique_task_ids - invalid_group_set - accumulated_set - solved_set

        # Log filtering details
        if tasks_to_filter:
            invalid_in_batch = unique_task_ids & invalid_group_set
            already_accumulated = unique_task_ids & accumulated_set
            already_solved = unique_task_ids & solved_set

            logging.info(f"[TaskFilter] Filtering {len(tasks_to_filter)} tasks: "
                        f"{len(invalid_in_batch)} invalid_group, "
                        f"{len(already_accumulated)} accumulated, "
                        f"{len(already_solved)} solved")

            # Log examples
            if invalid_in_batch:
                for task_id in list(invalid_in_batch)[:2]:
                    logging.info(f"[TaskFilter]   Dropping invalid_group: {task_id}")
            if already_accumulated:
                for task_id in list(already_accumulated)[:2]:
                    logging.info(f"[TaskFilter]   Dropping accumulated: {task_id}")
            if already_solved:
                for task_id in list(already_solved)[:2]:
                    logging.info(f"[TaskFilter]   Dropping solved: {task_id}")

        if not new_task_ids:
            # All task_ids filtered
            logging.warning("[TaskFilter] All task_ids in batch were filtered!")
            return None, set()

        if not tasks_to_filter:
            # No filtering needed
            return batch, new_task_ids

        # Apply filter
        keep_mask = ~np.isin(task_ids_array, list(tasks_to_filter))
        keep_indices = np.where(keep_mask)[0]

        filtered_batch = _slice_data_proto(batch, keep_indices)

        logging.info(f"[TaskFilter] Filtered batch: {original_count} -> {len(keep_indices)} samples ({len(new_task_ids)} unique tasks)")

        return filtered_batch, new_task_ids

    def _filter_tasks_for_training(self, batch):
        """
        Filter out samples that should not be used for training (non-accumulation mode).

        Filters applied:
        1. Invalid groups: task groups with >2 invalid traces (from rollout)
        2. Already solved: task_ids solved in previous batches

        Args:
            batch: DataProto batch to filter

        Returns:
            Tuple of (filtered_batch, is_empty)
            - filtered_batch: DataProto with filtered tasks removed (or original if none)
            - is_empty: True if all tasks were filtered out
        """
        import numpy as np
        from verl.protocol import _slice_data_proto

        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        if not task_ids:
            return batch, False

        task_ids_array = np.array(task_ids)
        unique_task_ids = set(task_ids)
        original_count = len(task_ids)

        # === Filter 1: Invalid groups (>2 invalid traces per task) ===
        # Stored in meta_info (batch-level metadata), not non_tensor_batch
        invalid_group_task_ids = batch.meta_info.get("invalid_group_task_ids", []) if batch.meta_info else []
        invalid_group_set = set(invalid_group_task_ids) if invalid_group_task_ids else set()

        # === Filter 2: Solved tasks ===
        solved_set = self.solved_task_ids if self.filter_solved_tasks else set()

        # Combine all filters
        tasks_to_filter = (unique_task_ids & invalid_group_set) | (unique_task_ids & solved_set)

        if not tasks_to_filter:
            # No filtering needed
            return batch, False

        # Log filtering details
        invalid_in_batch = unique_task_ids & invalid_group_set
        solved_in_batch = unique_task_ids & solved_set

        logging.info(f"[TaskFilter] Filtering {len(tasks_to_filter)} tasks: "
                    f"{len(invalid_in_batch)} invalid_group, {len(solved_in_batch)} solved")

        if invalid_in_batch:
            for task_id in list(invalid_in_batch)[:2]:
                logging.info(f"[TaskFilter]   Dropping invalid_group: {task_id}")
        if solved_in_batch:
            for task_id in list(solved_in_batch)[:2]:
                logging.info(f"[TaskFilter]   Dropping solved: {task_id}")

        # Check if all tasks are filtered
        remaining_task_ids = unique_task_ids - invalid_group_set - solved_set
        if not remaining_task_ids:
            logging.warning("[TaskFilter] All tasks in batch were filtered!")
            return None, True

        # Apply filter
        keep_mask = ~np.isin(task_ids_array, list(tasks_to_filter))
        keep_indices = np.where(keep_mask)[0]

        filtered_batch = _slice_data_proto(batch, keep_indices)

        logging.info(f"[TaskFilter] Filtered batch: {original_count} -> {len(keep_indices)} samples")

        return filtered_batch, False

    # =========================================================================
    # End of Batch Accumulation Helper Methods
    # =========================================================================

    def _get_next_task_batch(self) -> List[Dict[str, Any]]:
        """
        Fetches the next batch of task configurations from the local dataloader.
        Uses a persistent iterator to maintain position across calls.

        In overfit mode, resubmits the initial batch for repeated training instead of
        iterating through the dataset.

        If filter_solved_tasks is enabled, filters out tasks that have been solved
        (all rollouts succeeded) and fetches additional tasks to fill the batch.
        """
        # Overfit mode: resubmit initial batch instead of iterating dataset
        if self.config.task_manager.overfit:
            if self.initial_batch_cache is None:
                # First call: get batch from dataloader and cache it
                logging.info("Overfit mode: Caching initial batch for repeated training")
                self.current_dataloader_iter = iter(self.train_dataloader)
                self.initial_batch_cache = next(self.current_dataloader_iter)
            else:
                # Subsequent calls: return cached batch
                logging.info("Overfit mode: Reusing cached initial batch")
            return self.initial_batch_cache

        # Normal mode: iterate through dataset
        # Initialize iterator if not already created
        if self.current_dataloader_iter is None:
            self.current_dataloader_iter = iter(self.train_dataloader)

        try:
            task_configs = next(self.current_dataloader_iter)
        except StopIteration:
            self.current_epoch += 1
            logging.info(f"Dataloader exhausted. Starting epoch {self.current_epoch}.")

            # Epoch-based filtering: apply pending exclusions at epoch boundary
            unapplied = self.train_dataset.get_unapplied_exclusion_count()
            if unapplied > 0:
                logging.info(f"[TaskFilter] Applying {unapplied} exclusions at epoch {self.current_epoch}")
                self.train_dataset.apply_epoch_exclusions()
                self._rebuild_dataloader_for_epoch()
            else:
                # No new exclusions - just reset the iterator
                self.current_dataloader_iter = iter(self.train_dataloader)

            task_configs = next(self.current_dataloader_iter)

        # The dataloader returns a list of task dicts, which is what we need.
        return task_configs

    def _get_task_id(self, task: Dict[str, Any]) -> str:
        """Extract task_id from task config dict."""
        if "task_id" in task:
            return str(task["task_id"])
        elif "id" in task:
            return str(task["id"])
        return ""

    def _update_solved_tasks(self, completed_batch) -> Dict[str, Any]:
        """
        Analyze completed batch to identify tasks where ALL rollouts succeeded.
        Tasks with all eval_results >= threshold are marked as solved.

        Args:
            completed_batch: DataProto with rollout results

        Returns:
            Dict with metrics about solved task tracking
        """
        metrics = {
            "task_filter/num_solved_tasks_total": len(self.solved_task_ids),
            "task_filter/num_newly_solved": 0,
            "task_filter/num_tasks_in_batch": 0,
        }

        if not self.filter_solved_tasks:
            return metrics

        # Get task_ids and eval_results from batch
        task_ids = completed_batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        eval_results = completed_batch.batch.get("eval_results", None)
        if eval_results is None:
            logging.debug("[TaskFilter] No eval_results in batch, skipping solved task detection")
            return metrics

        if len(task_ids) == 0:
            return metrics

        # Group eval_results by task_id
        from collections import defaultdict
        task_to_eval_results: Dict[str, List[float]] = defaultdict(list)

        for idx, task_id in enumerate(task_ids):
            task_id_str = str(task_id)
            eval_result = float(eval_results[idx].item()) if hasattr(eval_results[idx], 'item') else float(eval_results[idx])
            task_to_eval_results[task_id_str].append(eval_result)

        metrics["task_filter/num_tasks_in_batch"] = len(task_to_eval_results)

        # Identify newly solved tasks (all rollouts >= threshold)
        newly_solved = []
        for task_id, results in task_to_eval_results.items():
            if task_id not in self.solved_task_ids:
                if all(r >= self.solved_task_threshold for r in results):
                    newly_solved.append(task_id)
                    self.solved_task_ids.add(task_id)
                    # Mark task for exclusion at next epoch boundary (epoch-based filtering)
                    if hasattr(self, 'train_dataset'):
                        self.train_dataset.mark_task_solved(task_id)
                    logging.info(
                        f"[TaskFilter] Task {task_id} SOLVED - will be excluded at next epoch (all {len(results)} rollouts >= {self.solved_task_threshold})"
                    )

        metrics["task_filter/num_newly_solved"] = len(newly_solved)
        metrics["task_filter/num_solved_tasks_total"] = len(self.solved_task_ids)

        # Track unapplied exclusions (pending for next epoch)
        if hasattr(self, 'train_dataset'):
            metrics["task_filter/unapplied_exclusions"] = self.train_dataset.get_unapplied_exclusion_count()
            metrics["task_filter/active_tasks_remaining"] = self.train_dataset.get_active_task_count()
            metrics["task_filter/current_epoch"] = self.current_epoch

        # Log task filter status
        unapplied = metrics.get("task_filter/unapplied_exclusions", 0)
        active_remaining = metrics.get("task_filter/active_tasks_remaining", "N/A")
        logging.info(
            f"[TaskFilter] Batch: {len(task_to_eval_results)} unique tasks | "
            f"This batch: +{len(newly_solved)} solved | "
            f"Cumulative: {len(self.solved_task_ids)} solved, {active_remaining} active | "
            f"Pending exclusion: {unapplied} (applied at epoch boundary)"
        )

        # NOTE: Epoch-based filtering - exclusions are applied in _get_next_task_batch()
        # when dataloader is exhausted (StopIteration), not immediately here

        return metrics

    def _connect_to_trainer_actor(self):
        """Verifies the connection to the AsyncRayPPOTrainer (now local object)."""
        logging.info("Attempting to connect to trainer...")
        if self.trainer_actor is None:
            raise ValueError("AsyncRayPPOTrainer instance was not provided.")
        try:
            # Direct method call since trainer is now a local object
            is_ready = self.trainer_actor.is_ready()
            if not is_ready:
                raise RuntimeError("AsyncRayPPOTrainer is not ready")
            logging.info("Successfully connected to AsyncRayPPOTrainer.")
        except Exception as e:
            logging.error(f"Could not communicate with AsyncRayPPOTrainer. Error: {e}")
            raise

    def run(self):
        """The main execution loop of the TrainerTaskManager."""
        logging.info("Starting main run loop...")
        
        # === Initial Validation Before Training ===
        if self.config.trainer.val_before_train:
            logging.info("val_before_train=True: Triggering initial validation...")
            # Send validation signal for initial model evaluation
            self._trigger_validation(step=0)
            logging.info("Initial validation signal sent to rollout cluster")
            
            # Check if val_only mode
            if self.config.trainer.val_only:
                logging.info("val_only=True: Exiting after initial validation")
                return
        
        # Check if there's an existing response to process first (recovery scenario)
        logging.info("Checking for existing response file...")
        
        # Debug: List files in batch directory
        try:
            batch_files = self.storage.list(self.config.storage.get_batch_path(), "*")
            logging.info(f"Files in {self.config.storage.get_batch_path()}: {batch_files}")
        except Exception as e:
            logging.warning(f"Failed to list batch files: {e}")
        
        if self.storage.exists(self.config.storage.get_batch_path("response.pt")):
            logging.info("Found existing response file, processing it first...")
            try:
                self._handle_completed_rollout()
            except Exception as e:
                logging.error(f"Failed to process existing response: {e}", exc_info=True)
                # Continue anyway to enter the main loop
        else:
            logging.info("No existing response file found, will check for request or publish new tasks...")
            # Initialize dataloader iterator if not already set (for non-recovery case)
            if self.current_dataloader_iter is None:
                self.current_dataloader_iter = iter(self.train_dataloader)
            # Only publish new tasks if no response exists
            self._publish_new_task_batch()

        while True:
            try:
                self._handle_completed_rollout()
            except Exception as e:
                logging.error(f"An unexpected error occurred in the main loop: {e}", exc_info=True)
                break
            time.sleep(self.config.task_manager.poll_interval_seconds)

    # =========================================================================
    # Phase 1: Simple Helper Methods
    # =========================================================================

    def _spawn_gpu_memory_thread(self) -> None:
        """Spawn GPU memory management thread if needed."""
        if getattr(self, 'processing_initial_response', False):
            logging.info("Processing initial response - params already on GPU")
            self.processing_initial_response = False
            return
        if self.gpu_management_thread is None or not self.gpu_management_thread.is_alive():
            logging.info("Spawning GPU memory management thread...")
            self.gpu_management_thread = threading.Thread(
                target=self.gpu_memory_manager.manage_memory_for_response,
                name="GPUMemoryManager"
            )
            self.gpu_management_thread.daemon = True
            self.gpu_management_thread.start()

    def _wait_for_gpu_ready(self) -> None:
        """Wait for GPU memory management to complete."""
        if self.gpu_management_thread and self.gpu_management_thread.is_alive():
            logging.info("Waiting for GPU memory management...")
            self.gpu_management_thread.join()
            logging.info("GPU memory management complete - parameters loaded to GPU")

    def _log_batch_statistics(self, batch, batch_id: Optional[int] = None) -> None:
        """Log batch statistics including trajectory count and unique task IDs."""
        if hasattr(batch, "batch") and batch.batch is not None and "rewards" in batch.batch:
            num_trajectories = len(batch.batch["rewards"])
            id_str = f"batch_{batch_id}" if batch_id is not None else "batch"
            logging.info(f"Received {id_str} with {num_trajectories} trajectories")

            if hasattr(batch, "non_tensor_batch") and "task_id" in batch.non_tensor_batch:
                task_ids = batch.non_tensor_batch["task_id"]
                if hasattr(task_ids, 'tolist'):
                    task_ids = task_ids.tolist()
                unique_task_ids = set(task_ids)
                logging.info(f"Batch contains {len(unique_task_ids)} unique tasks")

    def _cleanup_response_file(self, batch_id: Optional[int]) -> None:
        """Delete consumed response file unless debug mode."""
        if self.config.task_manager.debug:
            logging.info("Debug mode enabled: preserving response file")
            return
        if batch_id is not None:
            path = self.config.storage.get_batch_path(f"response_{batch_id}.pt")
        else:
            path = self.config.storage.get_batch_path("response.pt")
        self.storage.delete(path)
        logging.info(f"Response file deleted: {path}")

    # =========================================================================
    # Phase 2: Training Helper Methods
    # =========================================================================

    def _execute_training(self, batch_data) -> Optional[dict]:
        """Execute training. Returns checkpoint_info."""
        return self._execute_normal_ppo_training(batch_data)

    def _finalize_training(self, checkpoint_info: Optional[dict]) -> None:
        """Post-training finalization: phase2 + offload."""
        if checkpoint_info:
            logging.info("Executing checkpoint phase2 (FSDP upload + cleanup)...")
            self.trainer_actor._save_checkpoint_phase2(checkpoint_info)
            logging.info("Checkpoint phase2 completed")

        logging.info("Offloading parameters to CPU...")
        self.gpu_memory_manager.offload_parameters_to_cpu()

    # =========================================================================
    # Phase 3: Mode-Specific Helper Methods
    # =========================================================================

    def _poll_for_response(self) -> Optional[Tuple[Optional[int], Any]]:
        """
        Poll for completed rollout response.

        Returns:
            (batch_id, response_data) if response ready
            None if no response available

        Note: batch_id is int for async mode, None for sync mode
        """
        if self.async_queue_enabled:
            result = self.task_queue.poll_next_response(
                self.storage,
                path_builder=self.config.storage.get_batch_path
            )
            return result  # (batch_id, data) or None
        else:
            if not self.storage.exists(self.config.storage.get_batch_path("response.pt")):
                return None
            self.request_inflight = False

            # OPTIMIZATION: Spawn GPU thread BEFORE loading file to overlap I/O with GPU prep
            # This preserves the original sync mode optimization
            self._spawn_gpu_memory_thread()

            start_time = time.time()
            logging.info("Response file detected. Loading...")
            format_type = "safetensors" if getattr(self.config.storage, 'use_safetensors', False) else "torch"
            data = self.storage.load(self.config.storage.get_batch_path("response.pt"), format_type)
            load_time = time.time() - start_time
            logging.info(f"Response loaded in {load_time:.3f}s (format={format_type})")
            return (None, data)  # batch_id is None for sync mode

    def _publish_next_batch_for_mode(self, current_batch_id: Optional[int]) -> None:
        """Publish next batch using mode-appropriate method."""
        if self.async_queue_enabled:
            if self.task_queue.can_publish():
                new_batch_id = self.task_queue.get_next_batch_id()
                new_batch_data = self._get_next_task_batch()
                request_path = self.config.storage.get_batch_path(f"request_{new_batch_id}.pt")
                publish_start = time.time()
                self.storage.save(new_batch_data, request_path, "torch")
                self.task_queue.mark_published(new_batch_id)
                publish_time = time.time() - publish_start
                logging.info(f"⚡ Published request_{new_batch_id}.pt in {publish_time:.3f}s (queue maintained, rollout can start)")
            else:
                logging.info(f"Queue full ({self.task_queue.queue_size}), skipping publish")
        else:
            self.request_inflight = False
            self._publish_new_task_batch()

    # =========================================================================
    # Phase 4: Accumulation Helper Method
    # =========================================================================

    def _accumulate_batch(self, batch, batch_id: Optional[int] = None) -> AccumulationResult:
        """
        Accumulate batch for training. Handles:
        - Leftover from previous step
        - Task ID deduplication
        - Valid groups counting
        - Threshold checking
        - Merge and split when threshold reached

        Mode-agnostic: Does not handle response file deletion or batch publishing.

        Args:
            batch: The response batch to accumulate
            batch_id: In async mode, the batch_id from response file (e.g., 6 for response_6.pt).
                     This is used directly as the step number, ensuring checkpoint names
                     match response IDs. In sync mode, this is None and step is calculated.

        Returns:
            AccumulationResult with should_train, merged_batch, step_override, is_empty
        """
        from verl.protocol import DataProto, split_by_valid_groups

        # 1. Add leftover from previous training step
        if self.leftover_batch is not None:
            logging.info(f"[Accumulation] Adding leftover: {self.leftover_valid_groups} valid groups from step {self.leftover_step}")
            self.accumulated_batches.insert(0, self.leftover_batch)
            self.accumulated_step_numbers.insert(0, self.leftover_step)  # Track leftover's step number
            self.accumulated_valid_groups += self.leftover_valid_groups
            # Track leftover task_ids to prevent double-counting
            leftover_task_ids = self.leftover_batch.non_tensor_batch.get("task_id", [])
            if hasattr(leftover_task_ids, 'tolist'):
                leftover_task_ids = leftover_task_ids.tolist()
            self.accumulated_task_ids.update(set(leftover_task_ids))
            self.leftover_batch = None
            self.leftover_valid_groups = 0
            self.leftover_step = 0

        # 2. Filter duplicate task_ids (already seen in accumulated batches)
        filtered_batch, new_task_ids = self._filter_tasks_for_accumulation(batch)

        if filtered_batch is None:
            # All task_ids are duplicates - skip this batch entirely
            logging.warning("[Accumulation] Skipping batch - all task_ids are duplicates")
            return AccumulationResult(
                should_train=False,
                merged_batch=None,
                step_override=None,
                is_empty=True
            )

        # 3. Count valid groups and accumulate
        valid_groups, total_groups = self._count_valid_groups(filtered_batch)
        threshold = self._get_accumulation_threshold()

        # Determine current step based on mode:
        # - Async mode: batch_id IS the step (response_N → step N)
        # - Sync mode: calculate from accumulated steps or global_step
        if batch_id is not None:
            # Async mode: batch_id directly corresponds to step
            # This ensures checkpoint_N matches response_N
            current_step = batch_id
        elif self.accumulated_step_numbers:
            current_step = max(self.accumulated_step_numbers) + 1
        else:
            current_step = self.trainer_actor.global_step + 1

        logging.info(f"[Accumulation] Step {current_step}: {valid_groups}/{total_groups} valid groups (after dedup)")

        self.accumulated_batches.append(filtered_batch)
        self.accumulated_step_numbers.append(current_step)
        self.accumulated_valid_groups += valid_groups
        self.accumulated_task_ids.update(new_task_ids)

        # 4. Check if threshold reached
        if self.accumulated_valid_groups < threshold:
            logging.info(f"[Accumulation] Need more batches: {self.accumulated_valid_groups}/{threshold} valid groups")
            logging.info(f"[Accumulation] Accumulated {len(self.accumulated_batches)} batches so far")
            return AccumulationResult(
                should_train=False,
                merged_batch=None,
                step_override=None,
                is_empty=False
            )

        # 5. Threshold reached - merge and potentially split
        logging.info(f"[Accumulation] Threshold reached: {self.accumulated_valid_groups} >= {threshold}")
        logging.info(f"[Accumulation] Merging {len(self.accumulated_batches)} batches from steps: {self.accumulated_step_numbers}")
        logging.info(f"[Accumulation] Total unique task_ids: {len(self.accumulated_task_ids)}")

        # Merge all accumulated batches
        merged_batch = DataProto.concat(self.accumulated_batches)
        final_step = max(self.accumulated_step_numbers)

        # Always use split_by_valid_groups to filter out invalid groups
        # Invalid groups (std=0, no expert trace) waste memory
        expert_hashmap = getattr(self.trainer_actor, 'expert_hashmap', None)

        if self.accumulated_valid_groups > threshold:
            # More valid groups than threshold: split and keep leftover
            expected_leftover = self.accumulated_valid_groups - threshold
            logging.info(f"[Accumulation] Splitting: {self.accumulated_valid_groups} groups → {threshold} train + {expected_leftover} leftover")

            train_batch, self.leftover_batch = split_by_valid_groups(
                merged_batch, num_groups=threshold, expert_hashmap=expert_hashmap
            )
            # Count actual leftover and check for mismatch
            if self.leftover_batch is not None:
                self.leftover_valid_groups, _ = self._count_valid_groups(self.leftover_batch)
                self.leftover_step = final_step  # Track step number for leftover
            else:
                self.leftover_valid_groups = 0
                self.leftover_step = 0

            if self.leftover_valid_groups != expected_leftover:
                # Safety check: should not happen after deduplication fix
                logging.error(f"[Accumulation] Leftover mismatch (unexpected): expected {expected_leftover}, actual {self.leftover_valid_groups}")
                logging.error(f"[Accumulation] This indicates a bug - duplicates should have been filtered")
        else:
            # Exactly at threshold: filter out invalid groups (no leftover expected)
            # FIX: Previously passed merged_batch directly, including invalid groups
            # Now we call split_by_valid_groups to filter out invalid groups (same as original >= logic)
            logging.info(f"[Accumulation] Filtering: {self.accumulated_valid_groups} valid groups → {threshold} train (removing invalid)")

            train_batch, self.leftover_batch = split_by_valid_groups(
                merged_batch, num_groups=threshold, expert_hashmap=expert_hashmap
            )
            # No leftover when exactly at threshold
            self.leftover_valid_groups = 0
            self.leftover_step = 0

        # Log final training batch statistics
        merged_valid, merged_total = self._count_valid_groups(train_batch)
        logging.info(f"[Accumulation] Training batch: {merged_valid}/{merged_total} valid groups")
        if self.leftover_batch is not None:
            logging.info(f"[Accumulation] Leftover batch: {self.leftover_valid_groups} valid groups for next step")

        # 6. Clear accumulation state (but NOT leftover state)
        self._clear_accumulation_state()

        logging.info(f"[Accumulation] Set global_step to {final_step - 1}, train() will increment to {final_step}")

        return AccumulationResult(
            should_train=True,
            merged_batch=train_batch,
            step_override=final_step,
            is_empty=False
        )

    def _handle_completed_rollout(self):
        """
        Handle completed rollout in both async and sync modes.

        Unified implementation using extracted helper methods:
        - _poll_for_response: mode-specific response polling
        - _log_batch_statistics: batch stats logging
        - _accumulate_batch: mode-agnostic accumulation
        - _publish_next_batch_for_mode: mode-specific batch publishing
        - _spawn_gpu_memory_thread: GPU memory management
        - _wait_for_gpu_ready: wait for GPU ready
        - _execute_training: training execution
        - _finalize_training: post-training finalization
        - _cleanup_response_file: response file cleanup
        """
        # 1. Poll for response
        result = self._poll_for_response()
        if result is None:
            return
        batch_id, response_data = result

        if batch_id is not None:
            logging.info(f"Processing response_{batch_id}.pt")

        try:
            # 2. Log statistics and update solved tasks
            self._log_batch_statistics(response_data, batch_id)
            self._update_solved_tasks(response_data)

            # 3. Batch accumulation or direct training
            if self._should_accumulate():
                # Accumulation mode: filtering done inside _filter_tasks_for_accumulation
                # Pass batch_id for async mode: ensures step = batch_id (response_N → checkpoint_N)
                accum_result = self._accumulate_batch(response_data, batch_id=batch_id)

                if accum_result.is_empty:
                    # All tasks filtered (invalid_groups/duplicates/solved) - cleanup and request next
                    self._cleanup_response_file(batch_id)
                    self._publish_next_batch_for_mode(batch_id)
                    return

                if not accum_result.should_train:
                    # Still accumulating - cleanup, publish, offload, and wait
                    self._cleanup_response_file(batch_id)
                    self._publish_next_batch_for_mode(batch_id)
                    self._wait_for_gpu_ready()
                    self.gpu_memory_manager.offload_parameters_to_cpu()
                    return

                # Threshold reached - use merged batch for training
                response_data = accum_result.merged_batch
                if accum_result.step_override:
                    self.trainer_actor.global_step = accum_result.step_override - 1
            else:
                # Non-accumulation mode: filter invalid_groups and solved tasks
                response_data, is_empty = self._filter_tasks_for_training(response_data)
                if is_empty:
                    # All tasks filtered - skip training, request next
                    logging.info("[TaskFilter] Skipping batch - all tasks filtered")
                    self._cleanup_response_file(batch_id)
                    self._publish_next_batch_for_mode(batch_id)
                    return

            # 4. Async mode: Publish BEFORE training (critical pipelining optimization)
            if self.async_queue_enabled:
                self._publish_next_batch_for_mode(batch_id)

            # 5. GPU memory preparation
            self._spawn_gpu_memory_thread()
            self._wait_for_gpu_ready()

            # 6. Execute training
            checkpoint_info = self._execute_training(response_data)

            # 7. Update async queue global step
            if self.async_queue_enabled:
                self.task_queue.update_global_step(self.trainer_actor.global_step)
                logging.debug(f"Updated task queue to global_step={self.trainer_actor.global_step}")

            # 8. Post-training actions
            self._post_training_actions()

            # 9. Sync mode: Cleanup and publish AFTER training
            # Note: In accumulation mode, intermediate batches are cleaned in early returns,
            # but the final batch that triggers training must still be cleaned here.
            if not self.async_queue_enabled:
                self._cleanup_response_file(batch_id)
                self._publish_next_batch_for_mode(batch_id)

            # 10. Finalize (phase2 + offload)
            self._finalize_training(checkpoint_info)

            # 11. Async mode: Cleanup response file (after training)
            if self.async_queue_enabled:
                self._cleanup_response_file(batch_id)

        except Exception as e:
            batch_str = f"response_{batch_id}.pt" if batch_id is not None else "response.pt"
            logging.error(f"Error handling {batch_str}: {e}", exc_info=True)
            # Fatal training error – stop the main loop by re-raising so outer run breaks
            raise

    def _update_checkpoint_signal(self, new_model_path: str):
        """Deprecated: checkpoint directory itself is the signal; kept for compatibility."""
        logging.info("Checkpoint signal file no longer used; rollout will detect new checkpoint directory directly.")
    
    def _ensure_numpy_arrays(self, data_proto):
        """
        Defensive fallback: Ensure all values in non_tensor_batch are numpy arrays.
        
        This handles edge cases where serialization/deserialization might convert
        numpy arrays to Python lists, especially with dtype=object.
        
        Args:
            data_proto: DataProto that may have lists in non_tensor_batch
            
        Returns:
            DataProto with all non_tensor_batch values as numpy arrays
        """
        if hasattr(data_proto, 'non_tensor_batch') and data_proto.non_tensor_batch:
            import numpy as np
            
            # Check if task_id is a list - if so, the serialization issue occurred
            if 'task_id' in data_proto.non_tensor_batch:
                task_ids = data_proto.non_tensor_batch['task_id']
                if isinstance(task_ids, list):
                    logging.info("Detected task_id as list - applying numpy array conversion to all non_tensor_batch fields")
                    
                    # Convert all fields to numpy arrays
                    for key, value in data_proto.non_tensor_batch.items():
                        if isinstance(value, list):
                            data_proto.non_tensor_batch[key] = np.array(value, dtype=object)
                            logging.debug(f"Converted non_tensor_batch['{key}'] from list to numpy array")
                    
                    # Log summary
                    converted_keys = [k for k, v in data_proto.non_tensor_batch.items() 
                                    if isinstance(v, np.ndarray)]
                    logging.info(f"Numpy array conversion applied to {len(converted_keys)} fields: {converted_keys}")
        
        return data_proto
    
    def _save_dataloader_state(self, step: int) -> None:
        """
        Save the current dataloader state for recovery.
        Uses StatefulDataLoader's state_dict() to capture exact position.
        Also saves solved_task_ids, current_epoch, and dataset filtering state
        so they can be properly restored after recovery.

        Args:
            step: The global step number for this state
        """
        try:
            # Get the current state of the dataloader
            dataloader_state = self.train_dataloader.state_dict()

            # Get dataset filtering state (pending vs applied exclusions)
            dataset_filtering_state = None
            if hasattr(self, 'train_dataset') and hasattr(self.train_dataset, 'get_filtering_state'):
                dataset_filtering_state = self.train_dataset.get_filtering_state()

            # Bundle all state for complete recovery
            combined_state = {
                "dataloader_state": dataloader_state,
                "solved_task_ids": list(self.solved_task_ids),  # Convert set to list for serialization
                "current_epoch": self.current_epoch,  # Save epoch counter
                "dataset_filtering_state": dataset_filtering_state,  # Save dataset exclusion state
            }

            # Save the state to storage
            state_path = self.config.storage.get_checkpoint_path(f"dataloader_state_{step}.pt")
            self.storage.save(combined_state, state_path, "torch")

            unapplied = 0
            if dataset_filtering_state:
                unapplied = len(dataset_filtering_state.get("pending_exclusions", [])) - dataset_filtering_state.get("applied_exclusion_count", 0)

            logging.info(
                f"Saved dataloader state for step {step}: "
                f"epoch={self.current_epoch}, {len(self.solved_task_ids)} solved tasks, "
                f"{unapplied} pending exclusions"
            )

            # NOTE: Dataloader states are kept indefinitely on Azure for perfect recovery
            # No cleanup is performed to ensure all states are available

        except Exception as e:
            logging.error(f"Failed to save dataloader state: {e}")
            # Non-fatal: training can continue even if state save fails
    
    def _load_dataloader_state(self, step: int) -> bool:
        """
        Load dataloader state from a checkpoint.

        Restores in order:
        1. current_epoch - for proper epoch boundary detection
        2. solved_task_ids - the set of solved tasks
        3. dataset_filtering_state - restores dataset's active_indices to match saved state
        4. dataloader_state - position within the (now correctly sized) dataset

        This order is critical: the dataset must be restored to match the saved state
        BEFORE loading the dataloader position, otherwise indices will be misaligned.

        Args:
            step: The global step number to load state from

        Returns:
            bool: True if state was successfully loaded, False otherwise
        """
        try:
            state_path = self.config.storage.get_checkpoint_path(f"dataloader_state_{step}.pt")

            if not self.storage.exists(state_path):
                logging.warning(f"Dataloader state file not found: {state_path}")
                return False

            # Load the state from storage
            saved_state = self.storage.load(state_path, "torch")

            # Handle both old format (just dataloader_state) and new format (combined dict)
            if isinstance(saved_state, dict) and "dataloader_state" in saved_state:
                dataloader_state = saved_state["dataloader_state"]

                # 1. Restore current_epoch
                self.current_epoch = saved_state.get("current_epoch", 0)
                logging.info(f"Restored current_epoch={self.current_epoch}")

                # 2. Restore solved_task_ids
                solved_task_ids_list = saved_state.get("solved_task_ids", [])
                self.solved_task_ids = set(solved_task_ids_list)
                logging.info(f"Restored {len(self.solved_task_ids)} solved task IDs from checkpoint")

                # 3. Restore dataset filtering state (BEFORE loading dataloader state)
                dataset_filtering_state = saved_state.get("dataset_filtering_state")
                if dataset_filtering_state and hasattr(self, 'train_dataset'):
                    if hasattr(self.train_dataset, 'restore_filtering_state'):
                        # Use the new restore method that properly handles pending vs applied
                        self.train_dataset.restore_filtering_state(dataset_filtering_state)
                        logging.info(f"Restored dataset filtering state")
                    else:
                        # Fallback for datasets without the new method
                        for task_id in self.solved_task_ids:
                            self.train_dataset.mark_task_solved(task_id)
                        self.train_dataset.apply_epoch_exclusions()
                        logging.info(f"Applied {len(self.solved_task_ids)} exclusions (legacy mode)")
                elif self.solved_task_ids and hasattr(self, 'train_dataset'):
                    # Old format without dataset_filtering_state - apply all exclusions
                    for task_id in self.solved_task_ids:
                        self.train_dataset.mark_task_solved(task_id)
                    self.train_dataset.apply_epoch_exclusions()
                    logging.info(f"Applied {len(self.solved_task_ids)} exclusions (no filtering state in checkpoint)")

                # 4. Rebuild dataloader to match restored dataset size
                self._rebuild_dataloader_for_epoch()

            else:
                # Old format: just dataloader_state (backward compatibility)
                dataloader_state = saved_state
                logging.warning("Old dataloader state format detected - solved_task_ids/epoch not restored")

            # 5. Apply the dataloader position state
            self.train_dataloader.load_state_dict(dataloader_state)

            # Reset the iterator to pick up from the loaded state
            self.current_dataloader_iter = iter(self.train_dataloader)

            logging.info(
                f"Successfully loaded dataloader state from step {step}: "
                f"epoch={self.current_epoch}, {len(self.solved_task_ids)} solved, "
                f"{len(self.train_dataset)} active tasks"
            )
            return True

        except Exception as e:
            logging.error(f"Failed to load dataloader state: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    
    def _trigger_validation(self, step: int = None):
        """
        Trigger validation by sending signal to rollout cluster.

        Args:
            step: Global step for validation. If None, uses trainer's current global_step
        """
        if step is None:
            # Get current global step from trainer
            step = getattr(self.trainer_actor, 'global_step', 0)

        validation_signal_path = self.config.storage.get_validation_path(f"validate_step_{step}.signal")

        try:
            # Create validation signal file
            self.storage.save("", validation_signal_path, "text")
            logging.info(f"Created validation signal: {validation_signal_path}")
        except Exception as e:
            logging.error(f"Failed to create validation signal: {e}")
            raise

    def _execute_normal_ppo_training(self, batch_data, save_checkpoint: bool = True) -> dict:
        """
        Normal PPO mode: train() only.

        Note: train() now returns checkpoint_info dict (phase1 only).
        Phase2 (FSDP upload) must be called separately after batch publishing.

        Args:
            batch_data: Rollout batch data
            save_checkpoint: Whether to save checkpoint after training

        Returns:
            Checkpoint info dict for phase2 (or None if save_checkpoint=False)
        """
        logging.info("Normal PPO: submitting training job")
        train_start = time.time()
        checkpoint_info = self.trainer_actor.train(batch_data, save_checkpoint=save_checkpoint)
        logging.info(f"Training completed in {time.time() - train_start:.3f}s")
        return checkpoint_info

    def _post_training_actions(self):
        """Common post-training: save dataloader state + validation check."""
        self._save_dataloader_state(self.trainer_actor.global_step)

        if (self.config.trainer.val_freq > 0 and
            self.trainer_actor.global_step % self.config.trainer.val_freq == 0):
            logging.info(f"Triggering validation at step {self.trainer_actor.global_step}")
            self._trigger_validation()

    def _publish_new_task_batch(self):
        """
        Gets a new task batch from local dataloader, creates a request, and publishes it.
        This method now uses local data loading instead of remote calls.
        """
        if self.async_queue_enabled:
            # Async queue mode: handled in _handle_completed_rollout
            # This method should not be called directly in async mode
            logging.warning("_publish_new_task_batch called in async mode - ignoring")
            return

        # Check memory flag first
        if self.request_inflight:
            logging.info("Request already in-flight (memory flag), waiting for response...")
            return

        # Priority check: if response exists, consume it first before publishing new requests
        if self.storage.exists(self.config.storage.get_batch_path("response.pt")):
            logging.info(
                "Response file (batch/response.pt) already exists, will consume it first before publishing new requests..."
            )
            return

        # Debug mode check: if both request and response exist, wait in polling state
        if self.config.task_manager.debug and self.storage.exists(self.config.storage.get_batch_path("request.pt")) and self.storage.exists(self.config.storage.get_batch_path("response.pt")):
            logging.info("Debug mode: both request.pt and response.pt exist, waiting in polling state...")
            return

        # Check file system state
        if self.storage.exists(self.config.storage.get_batch_path("request.pt")):
            logging.info("Request file (batch/request.pt) already exists, waiting for rollout cluster to process...")
            return

        try:
            logging.info("Getting new input batch from local dataloader...")
            batch_start = time.time()
            input_batch = self._get_next_task_batch()
            batch_time = time.time() - batch_start
            logging.info(f"Input batch retrieved in {batch_time:.3f}s")

            if not input_batch:
                logging.warning("Local dataloader returned an empty input batch. Skipping publication.")
                return

            # Log batch details
            if isinstance(input_batch, list):
                logging.info(f"Publishing batch with {len(input_batch)} task configurations")
                # Log sample task IDs if available
                sample_tasks = input_batch[:3]  # Show first 3 tasks
                task_info = []
                for task in sample_tasks:
                    if isinstance(task, dict) and "task_id" in task:
                        task_info.append(task["task_id"])
                if task_info:
                    logging.info(f"Sample task IDs: {task_info}{'...' if len(input_batch) > 3 else ''}")

            # Save rollout request
            request_data = {
                "tasks": input_batch,
            }

            save_start = time.time()
            self.storage.save(request_data, self.config.storage.get_batch_path("request.pt"), "torch")
            request_path_abs = self.config.storage.get_batch_path("request.pt")
            save_time = time.time() - save_start
            logging.info(f"Published rollout request -> {request_path_abs} (saved in {save_time:.3f}s)")

            self.request_inflight = True

        except Exception as e:
            logging.error(f"Failed to publish new task batch: {e}", exc_info=True)



    # -------------------------
    #  Helper: preprocess batch
    # -------------------------
    def _preprocess_batch(self, batch):
        """Convert torch.Tensor fields that downstream metrics expect as lists.

        Specifically converts `eval_results` and `format_rewards` in batch.batch
        from tensors to python lists, mirroring the format produced inside
        RayPPOTrainer.fit in single-cluster mode.
        """
        try:
            from verl.protocol import DataProto
            import torch

            print(f"before preprocess batch: {batch}")
            if isinstance(batch, DataProto):
                for key in ("eval_results", "format_rewards"):
                    if key in batch.batch and isinstance(batch.batch[key], torch.Tensor):
                        batch.batch[key] = batch.batch[key].detach().cpu().tolist()
                # Additionally convert rewards tensor if present
                if "rewards" in batch.batch and isinstance(batch.batch["rewards"], torch.Tensor):
                    batch.batch["rewards"] = batch.batch["rewards"].detach().cpu().tolist()
            print(f"after preprocess batch: {batch}")
        except Exception as _e:
            # If preprocessing fails, log but continue with original batch
            logging.warning(f"Batch preprocessing skipped due to error: {_e}")
        return batch
