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

"""Rollout orchestrator - Clean coordination layer for rollout cluster."""

import asyncio
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

from verl.communication.storage import Storage
from verl.single_controller.base.worker_group import WorkerGroup
from verl.task_manager.checkpoint_manager import CheckpointManager
from verl.task_manager.core.component_bundle import ComponentBundle
from verl.task_manager.services.env_worker_pool import EnvWorkerPool
from verl.task_manager.services.k_round_processor import KRoundProcessor
from verl.task_manager.services.rollout_service import RolloutService
from verl.trainer.config import PPOConfig
from verl.utils.performance_logger import PerformanceLogger
from verl.utils.py_functional import get_hostname_and_ip

logger = logging.getLogger(__name__)


class RolloutOrchestrator:
    """
    Clean orchestrator for rollout cluster operations.
    
    This class provides a simplified, service-oriented architecture for managing
    rollout operations. It delegates specific responsibilities to dedicated services
    while maintaining a clean, maintainable coordination layer.
    
    Can be initialized either with individual components (legacy) or with a 
    pre-initialized ComponentBundle (parallel initialization).
    """
    
    def __init__(
        self,
        config: PPOConfig = None,
        rollout_worker_group: WorkerGroup = None,
        tokenizer=None,
        processor=None,
        val_dataloader=None,
        logger_tracker=None,
        component_bundle: ComponentBundle = None,
        original_worker_group: WorkerGroup = None,
    ):
        """
        Initialize RolloutOrchestrator with components or bundle.
        
        Args:
            config: PPO configuration
            rollout_worker_group: Worker group for rollout (legacy)
            tokenizer: Tokenizer for text processing (legacy)
            processor: Processor for data preparation (legacy)
            val_dataloader: Optional validation dataloader (legacy)
            logger_tracker: Optional logger for metrics (legacy)
            component_bundle: Pre-initialized components (parallel init)
            original_worker_group: Original worker group to keep alive (Ray PR #45699 fix)
        """
        if component_bundle is not None:
            # Initialize from pre-initialized bundle (parallel initialization path)
            # Config must be provided when using bundle
            assert config is not None, "Config must be provided when using component_bundle"
            print("rollout orchestrator init from component bundle")
            self.config = config
            self._init_from_bundle(component_bundle)
        else:
            # Initialize from individual components (legacy path)
            self._init_from_components(
                config, rollout_worker_group, tokenizer, processor, 
                val_dataloader, logger_tracker, original_worker_group
            )
    
    def _init_from_bundle(self, bundle: ComponentBundle):
        """
        Initialize from pre-initialized component bundle (parallel initialization).
        
        Args:
            bundle: ComponentBundle with all components ready
        """
        logger.info("Initializing RolloutOrchestrator from ComponentBundle (parallel init)")
        
        # Store bundle data - config is already set in __init__
        self.rollout_worker_group = bundle.rollout_worker_group
        self.tokenizer = bundle.data_components['tokenizer']
        self.processor = bundle.data_components['processor']
        self.poll_interval = self.config.task_manager.poll_interval_seconds
        
        # Keep original worker group reference alive (Ray PR #45699 fix)
        self._original_worker_group = bundle.original_worker_group
        
        # System information
        self.hostname, self.ip = get_hostname_and_ip()
        logger.info(f"RolloutOrchestrator running on {self.hostname} ({self.ip})")

        # Detect async queue mode (must be before services initialization)
        # Use getattr for safety in case attributes are not initialized
        enable_separate_cluster = getattr(self.config.algorithm, 'enable_separate_cluster', True)
        enable_async_queue = getattr(self.config.algorithm, 'enable_async_queue', False)
        self.async_queue_enabled = enable_separate_cluster and enable_async_queue

        if self.async_queue_enabled:
            logger.info(f"Async queue ENABLED: will process requests in FIFO order")
        else:
            logger.info("Async queue DISABLED: using synchronous task exchange")

        # Use pre-initialized components
        self.checkpoint_manager = bundle.checkpoint_manager
        self.env_worker_pool = bundle.env_worker_pool
        
        # Verify checkpoint manager has distributed downloaders (for Azure)
        if self.config.storage.backend == "azure":
            if hasattr(self.checkpoint_manager, 'downloaders') and self.checkpoint_manager.downloaders:
                logger.info(f"CheckpointManager has {len(self.checkpoint_manager.downloaders)} distributed downloaders (from bundle)")
            else:
                logger.error("WARNING: CheckpointManager has no distributed downloaders despite Azure backend!")
                logger.error("This will prevent checkpoint downloads from working.")
        
        # Create storage from checkpoint manager
        self.storage = self.checkpoint_manager.storage

        # Parallel I/O manager
        from verl.task_manager.services.parallel_io_manager import ParallelIOManager
        self.parallel_io_manager = ParallelIOManager(max_workers=2)
        logger.info("ParallelIOManager initialized")

        # Performance monitoring
        self.performance_logger = self._setup_performance_monitoring()

        # Initialize remaining services
        self._initialize_remaining_services(bundle.data_components)
        
        # Mark as initialized (components are already ready)
        self.initialized = True

        # Log initialization summary
        timing_summary = bundle.get_timing_summary()
        logger.info(f"Parallel initialization completed in {timing_summary['total_time']:.1f}s "
                   f"(efficiency: {timing_summary['parallel_efficiency']:.2%})")
        
        # Log configuration summary
        self._log_configuration()
    
    def _init_from_components(
        self, 
        config: PPOConfig, 
        rollout_worker_group: WorkerGroup,
        tokenizer, 
        processor, 
        val_dataloader, 
        logger_tracker,
        original_worker_group: WorkerGroup = None
    ):
        """
        Initialize from individual components (legacy path).
        
        Args:
            config: PPO configuration
            rollout_worker_group: Worker group for rollout
            tokenizer: Tokenizer for text processing
            processor: Processor for data preparation
            val_dataloader: Optional validation dataloader
            logger_tracker: Optional logger for metrics
            original_worker_group: Original worker group to keep alive (Ray PR #45699 fix)
        """
        logger.info("Initializing RolloutOrchestrator from individual components (legacy)")
        
        self.config = config
        self.rollout_worker_group = rollout_worker_group
        self.tokenizer = tokenizer
        self.processor = processor
        self.poll_interval = config.task_manager.poll_interval_seconds

        # Keep original worker group reference alive to prevent Ray's weak reference
        # garbage collection issue. See Ray PR #45699 for details.
        # https://github.com/ray-project/ray/pull/45699
        self._original_worker_group = original_worker_group

        # System information
        self.hostname, self.ip = get_hostname_and_ip()
        logger.info(f"RolloutOrchestrator running on {self.hostname} ({self.ip})")

        # Detect async queue mode
        # Use getattr for safety in case attributes are not initialized
        enable_separate_cluster = getattr(self.config.algorithm, 'enable_separate_cluster', True)
        enable_async_queue = getattr(self.config.algorithm, 'enable_async_queue', False)
        self.async_queue_enabled = enable_separate_cluster and enable_async_queue

        if self.async_queue_enabled:
            logger.info(f"Async queue ENABLED: will process requests in FIFO order")
        else:
            logger.info("Async queue DISABLED: using synchronous task exchange")
        
        # Initialize storage backend
        self.storage = self._create_storage()
        
        # Performance monitoring (must be before services that use it)
        self.performance_logger = self._setup_performance_monitoring()
        
        # Initialize core services
        self._initialize_services(val_dataloader, logger_tracker)
        
        # Initialize with coordination (legacy initialization check)
        self.initialized = self._initialize_with_coordinator()

        # Log configuration summary
        self._log_configuration()
    
    
    def _create_storage(self) -> Storage:
        """Create storage backend based on configuration."""
        backend_config = {}
        if self.config.storage.backend == "azure":
            backend_config = (
                self.config.storage.azure.__dict__ 
                if hasattr(self.config.storage.azure, '__dict__') 
                else self.config.storage.azure
            )
        elif self.config.storage.backend == "filesystem":
            backend_config = {"path": self.config.storage.filesystem.path}
        
        return Storage(self.config.storage.backend, backend_config)
    
    def _initialize_services(self, val_dataloader, logger_tracker):
        """Initialize all required services."""
        self.env_worker_pool = EnvWorkerPool(self.config)

        # Parallel I/O manager for optimized checkpoint/response operations
        from verl.task_manager.services.parallel_io_manager import ParallelIOManager
        self.parallel_io_manager = ParallelIOManager(max_workers=2)
        logger.info("ParallelIOManager initialized")
        
        # Create distributed downloaders for Azure backend (with retry logic)
        distributed_downloaders = None
        if self.config.storage.backend == "azure":
            logger.info("Creating distributed downloaders for Azure backend...")
            distributed_downloaders = self._create_distributed_downloaders_for_checkpoint_manager()
            if distributed_downloaders:
                logger.info(f"Created {len(distributed_downloaders)} distributed downloaders")
            else:
                logger.warning("Failed to create distributed downloaders - checkpoint downloads may fail")
        
        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            config=self.config,
            storage=self.storage,
            worker_group=self.rollout_worker_group,
            distributed_downloaders=distributed_downloaders  # Pass downloaders
        )
        logger.info("CheckpointManager initialized")
        
        # K-round processor
        num_rollout_workers = len(self.rollout_worker_group._workers)
        self.k_round_processor = KRoundProcessor(self.config, num_rollout_workers)
        self.k_round_processor.set_tokenizer(self.tokenizer)
        
        # Rollout service
        self.rollout_service = RolloutService(
            config=self.config,
            env_worker_pool=self.env_worker_pool,
            rollout_worker_group=self.rollout_worker_group,
            k_round_processor=self.k_round_processor,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        
        # Validation adapter (optional) - uses RolloutService for execution
        self.validation_adapter = None
        if val_dataloader is not None and logger_tracker is not None:
            from verl.task_manager.services.validation_adapter import ValidationAdapter
            
            # Create lightweight validation adapter that delegates to RolloutService
            self.validation_adapter = ValidationAdapter(
                config=self.config,
                rollout_service=self.rollout_service,  # Reuse RolloutService
                storage=self.storage,
                val_dataloader=val_dataloader,
                logger_tracker=logger_tracker,
                performance_logger=self.performance_logger,
            )
            logger.info("ValidationAdapter initialized (using RolloutService for execution)")
        else:
            logger.info("Validation disabled")
        
        # Legacy initialization coordinator (only for verification)
        # Note: Not used in parallel init path since components are already created
        if not hasattr(self, '_parallel_init_used'):
            self.init_coordinator = InitializationCoordinator(
                config=self.config,
                checkpoint_manager=self.checkpoint_manager,
                rollout_worker_group=self.rollout_worker_group,
                env_worker_pool=self.env_worker_pool,
            )
    
    def _initialize_remaining_services(self, data_components: Dict[str, Any]):
        """
        Initialize remaining services for parallel initialization path.
        
        Args:
            data_components: Data components from bundle
        """
        # K-round processor
        num_rollout_workers = len(self.rollout_worker_group._workers)
        self.k_round_processor = KRoundProcessor(self.config, num_rollout_workers)
        self.k_round_processor.set_tokenizer(self.tokenizer)
        
        # Rollout service
        self.rollout_service = RolloutService(
            config=self.config,
            env_worker_pool=self.env_worker_pool,
            rollout_worker_group=self.rollout_worker_group,
            k_round_processor=self.k_round_processor,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        
        # Validation adapter (optional)
        val_dataloader = data_components.get('val_dataloader')
        logger_tracker = data_components.get('logger')
        
        self.validation_adapter = None
        if val_dataloader is not None and logger_tracker is not None:
            from verl.task_manager.services.validation_adapter import ValidationAdapter
            
            self.validation_adapter = ValidationAdapter(
                config=self.config,
                rollout_service=self.rollout_service,
                storage=self.storage,
                val_dataloader=val_dataloader,
                logger_tracker=logger_tracker,
                performance_logger=self.performance_logger,
            )
            logger.info("ValidationAdapter initialized (using RolloutService for execution)")
        else:
            logger.info("Validation disabled")
        
        # Mark that we used parallel init (no legacy coordinator needed)
        self._parallel_init_used = True
    
    def _setup_performance_monitoring(self) -> Optional[PerformanceLogger]:
        """Setup performance monitoring if enabled."""
        perf_config = getattr(self.config, "performance_monitoring", None)
        if perf_config and getattr(perf_config, "enabled", False):
            performance_logger = PerformanceLogger()
            logger.info("Performance monitoring enabled")
            return performance_logger
        else:
            logger.info("Performance monitoring disabled")
            return None
    
    def _initialize_with_coordinator(self) -> bool:
        """
        Initialize the rollout cluster using the initialization coordinator.
        
        Returns:
            True if initialization successful, False otherwise
        """
        logger.info("Starting rollout cluster initialization...")
        
        try:
            # Run initialization through coordinator
            success = asyncio.run(self.init_coordinator.initialize())
            
            if success:
                status = self.init_coordinator.get_status()
                logger.info("Rollout cluster initialization completed successfully")
                logger.info(f"Initialization status: {status}")
                return True
            else:
                logger.error("Rollout cluster initialization failed")
                status = self.init_coordinator.get_status()
                logger.error(f"Initialization status: {status}")
                return False
                
        except Exception as e:
            logger.error(f"Initialization coordinator failed: {e}", exc_info=True)
            return False
    
    def _find_pending_requests(self) -> list:
        """Find all pending request files and extract batch IDs."""
        try:
            batch_files = self.storage.list(
                self.config.storage.get_batch_path(),
                "request_*.pt"
            )

            batch_ids = []
            for file in batch_files:
                # Extract batch_id from "batch/request_123.pt"
                import re
                match = re.search(r'request_(\d+)\.pt', file)
                if match:
                    batch_ids.append(int(match.group(1)))

            return sorted(batch_ids)

        except Exception as e:
            logger.error(f"Failed to list pending requests: {e}")
            return []

    def _is_debug_mode_blocking_async(self, batch_id: int) -> bool:
        """Check if debug mode should block processing for async queue."""
        if not self.config.task_manager.debug:
            return False

        request_path = self.config.storage.get_batch_path(f"request_{batch_id}.pt")
        response_path = self.config.storage.get_batch_path(f"response_{batch_id}.pt")

        return (
            self.storage.exists(request_path) and
            self.storage.exists(response_path)
        )

    def _load_task_batch_async(self, batch_id: int) -> Optional[list]:
        """Load and validate task batch for async queue mode."""
        try:
            request_path = self.config.storage.get_batch_path(f"request_{batch_id}.pt")

            start_time = time.time()
            task_configs = self.storage.load(request_path, "torch")
            load_time = time.time() - start_time
            logger.info(f"Task batch_{batch_id} loaded in {load_time:.3f}s")

            # Validate structure
            if not isinstance(task_configs, list) or (
                task_configs and not isinstance(task_configs[0], dict)
            ):
                logger.error(f"Invalid task config structure for batch_{batch_id}: {type(task_configs)}")
                self.storage.delete(request_path)
                return None

            # Log sample task IDs
            sample_ids = [
                task.get("task_id", task.get("id", "unknown"))
                for task in task_configs[:3]
            ]
            if sample_ids:
                suffix = "..." if len(task_configs) > 3 else ""
                logger.info(f"Sample task IDs: {sample_ids}{suffix}")

            return task_configs

        except Exception as e:
            logger.error(f"Error loading task batch_{batch_id}: {e}")
            return None

    def _save_response_async(self, batch_id: int, response_batch):
        """Save response batch with batch ID for async queue mode."""
        response_path = self.config.storage.get_batch_path(f"response_{batch_id}.pt")

        # Ensure old response is removed (shouldn't exist, but be defensive)
        delete_start = time.time()
        if self.storage.exists(response_path):
            self.storage.delete(response_path)
            delete_time = time.time() - delete_start
            logger.info(f"  ⏱️  Deleted old response_{batch_id}.pt: {delete_time:.3f}s")

        # Save new response
        save_internal_start = time.time()

        # Use safetensors format if configured (9-12x faster for large tensors)
        format_type = "safetensors" if getattr(self.config.storage, 'use_safetensors', False) else "torch"
        self.storage.save(response_batch, response_path, format_type)

        save_internal_time = time.time() - save_internal_start
        logger.info(f"  ⏱️  Storage.save() (serialize + upload): {save_internal_time:.3f}s")

        logger.info(f"Response saved: response_{batch_id}.pt (format={format_type})")

    def _priority_checkpoint_check(self) -> bool:
        """
        Priority checkpoint check BEFORE processing any request.

        This ensures rollout always uses the latest model.

        Returns:
            True if a new checkpoint was loaded, False otherwise
        """
        # Skip in debug mode
        if self.config.task_manager.debug:
            logger.debug("Debug mode: Skipping priority checkpoint check")
            return False

        try:
            logger.debug("Checking for new checkpoint (priority)...")

            # Check if new checkpoint is available
            latest_step = self.checkpoint_manager.get_latest_checkpoint_step()

            if not latest_step:
                return False

            if latest_step == self.checkpoint_manager.last_loaded_checkpoint_step:
                logger.debug(f"Already at latest checkpoint (step {latest_step})")
                return False

            # New checkpoint available - load it with priority
            logger.info(
                f"🔥 PRIORITY: Loading newer checkpoint global_step_{latest_step} "
                f"BEFORE processing request"
            )

            checkpoint_start = time.time()
            success = self.checkpoint_manager.check_and_load_new_checkpoint()
            checkpoint_time = time.time() - checkpoint_start

            if success:
                logger.info(f"✓ Checkpoint loaded in {checkpoint_time:.3f}s (ready for rollout)")

            return success

        except Exception as e:
            logger.error(f"Error during priority checkpoint check: {e}")
            return False

    def _log_configuration(self):
        """Log orchestrator configuration summary."""
        logger.info("=== ROLLOUT ORCHESTRATOR CONFIGURATION ===")
        logger.info("Mode: STANDARD RL")
        logger.info(f"Environment workers: {len(self.env_worker_pool.workers)}")
        logger.info(f"Rollout workers: {len(self.rollout_worker_group._workers)}")
        logger.info(f"Max steps per environment: {self.config.env.max_steps}")

        logger.info(f"Rollout per task (rollout_n): {self.config.worker.rollout.n}")
        logger.info(f"Polling interval: {self.poll_interval}s")
        logger.info(f"Storage backend: {self.config.storage.backend}")
        logger.info(f"Debug mode: {'Enabled' if self.config.task_manager.debug else 'Disabled'}")

        # Async queue status
        if self.async_queue_enabled:
            logger.info(f"Async queue: ENABLED (queue_size={self.config.algorithm.async_queue_size})")
        else:
            logger.info("Async queue: DISABLED (synchronous mode)")

        logger.info(f"Validation: {'Enabled' if self.validation_adapter else 'Disabled'}")
        logger.info("==========================================")
    
    def run(self):
        """
        Main orchestration loop.
        
        Implements a clean two-layer polling architecture:
        1. Checkpoint updates (highest priority)
        2. Business logic (tasks and validation)
        """
        logger.info("RolloutOrchestrator started with optimized polling architecture")
        
        cleanup_counter = 0
        cleanup_interval = 100
        
        while True:
            try:
                # Layer 1: Checkpoint updates (highest priority)
                checkpoint_updated = self._handle_checkpoint_updates()
                
                # Azure optimization: cleanup temp_dir after checkpoint loading
                # Skip in debug mode since we don't load checkpoints
                if checkpoint_updated and self.config.storage.backend == "azure" and not self.config.task_manager.debug:
                    self._cleanup_azure_temp_dir()
                
                # Layer 2: Business processing
                self._handle_business_logic()
                
                # Periodic maintenance
                cleanup_counter += 1
                if cleanup_counter >= cleanup_interval:
                    self._perform_periodic_cleanup()
                    cleanup_counter = 0
                
            except KeyboardInterrupt:
                logger.info("Received interrupt signal, shutting down...")
                break
            except Exception as e:
                logger.error(f"Error in orchestration loop: {e}", exc_info=True)
                break
            
            time.sleep(self.poll_interval)
    
    def _handle_checkpoint_updates(self) -> bool:
        """
        Handle checkpoint updates with priority.
        
        Returns:
            True if a new checkpoint was loaded
        """
        # Skip checkpoint operations in debug mode
        if self.config.task_manager.debug:
            logger.debug("Debug mode: Skipping checkpoint download and loading")
            # In debug mode, mark as initialized immediately if not already
            if not self.initialized:
                logger.info("Debug mode: Marking cluster as initialized without checkpoint")
                self.initialized = True
            return False
        
        success = self.checkpoint_manager.check_and_load_new_checkpoint()
        
        # If this is the first checkpoint load and we weren't initialized yet,
        # mark as initialized (fallback for cases where coordinator didn't run)
        if success and not self.initialized:
            logger.info("First checkpoint loaded - marking cluster as initialized")
            self.initialized = True
        
        return success
    
    def _handle_business_logic(self):
        """Handle rollout tasks and validation signals."""
        # Only process business logic if initialized
        if not self.initialized:
            logger.debug("Cluster not yet initialized, skipping business logic")
            return

        # Check for new rollout tasks
        self._check_for_rollout_tasks()

        # Check for validation signals
        if self.validation_adapter:
            # Check for signals and execute validation if needed
            signals = self.validation_adapter.check_for_signals()
            for global_step in signals:
                self.validation_adapter.execute_validation(global_step)
    
    def _check_for_rollout_tasks(self):
        """
        Check for and process new rollout task requests.

        ✨ OPTIMIZATION:
        1. Priority checkpoint check BEFORE processing any request
        2. Parallel response upload + next checkpoint download
        """
        if self.async_queue_enabled:
            # === STEP 1: PRIORITY CHECKPOINT CHECK ===
            # Always check for new checkpoint BEFORE processing any request
            checkpoint_loaded = self._priority_checkpoint_check()
            if checkpoint_loaded:
                logger.info("✓ Loaded new checkpoint before processing request")

            # === STEP 2: FIND PENDING REQUESTS ===
            pending_requests = self._find_pending_requests()

            if not pending_requests:
                return  # No requests available

            # Process oldest request first (FIFO)
            oldest_batch_id = min(pending_requests)
            request_path = self.config.storage.get_batch_path(f"request_{oldest_batch_id}.pt")

            logger.info(f"Processing request_{oldest_batch_id}.pt (pending: {len(pending_requests)})")

            # Debug mode check
            if self._is_debug_mode_blocking_async(oldest_batch_id):
                logger.info(f"Debug mode: response_{oldest_batch_id}.pt already exists, waiting...")
                return

            # === STEP 3: LOAD AND EXECUTE ROLLOUT ===
            task_configs = self._load_task_batch_async(oldest_batch_id)
            if not task_configs:
                return

            logger.info(f"Executing rollout for batch_{oldest_batch_id} ({len(task_configs)} tasks)")
            rollout_start = time.time()

            response_batch = self.rollout_service.execute_full_rollout(
                task_configs,
                performance_logger=self.performance_logger
            )

            rollout_time = time.time() - rollout_start
            logger.info(f"Rollout execution completed in {rollout_time:.3f}s")

            # === STEP 4: PARALLEL I/O ===
            # Upload response + Download next checkpoint in parallel
            response_path = self.config.storage.get_batch_path(f"response_{oldest_batch_id}.pt")

            # Skip checkpoint download in debug mode
            skip_checkpoint = self.config.task_manager.debug

            parallel_start = time.time()
            upload_success, checkpoint_loaded = self.parallel_io_manager.execute_parallel_io(
                storage=self.storage,
                response_path=response_path,
                response_data=response_batch,
                checkpoint_manager=self.checkpoint_manager,
                skip_checkpoint_download=skip_checkpoint
            )
            parallel_time = time.time() - parallel_start

            logger.info(f"⚡ Parallel I/O completed in {parallel_time:.3f}s")
            if checkpoint_loaded:
                logger.info("✓ Next checkpoint pre-loaded (ready for next request)")

            # === STEP 5: CLEANUP ===
            if not self.config.task_manager.debug:
                self.storage.delete(request_path)
                logger.info(f"Deleted request_{oldest_batch_id}.pt")

            # Log performance summary
            total_time = rollout_time + parallel_time
            logger.info(f"📊 Total request processing time: {total_time:.3f}s")
            logger.info(f"   - Rollout: {rollout_time:.3f}s ({rollout_time/total_time*100:.1f}%)")
            logger.info(f"   - Parallel I/O: {parallel_time:.3f}s ({parallel_time/total_time*100:.1f}%)")

        else:
            # === SYNCHRONOUS MODE ===
            # Priority checkpoint check (moved from Layer 1 to here)
            self._priority_checkpoint_check()

            if not self.storage.exists(self.config.storage.get_batch_path("request.pt")):
                return

            # Debug mode check
            if self._is_debug_mode_blocking():
                logger.info("Debug mode: both request.pt and response.pt exist, waiting...")
                return

            # Load and validate task batch
            task_configs = self._load_task_batch()
            if not task_configs:
                return

            # Execute rollout
            logger.info(f"Processing batch with {len(task_configs)} tasks")
            rollout_start = time.time()

            response_batch = self.rollout_service.execute_full_rollout(
                task_configs,
                performance_logger=self.performance_logger
            )

            rollout_time = time.time() - rollout_start
            logger.info(f"Rollout execution completed in {rollout_time:.3f}s")

            # Save response (synchronous)
            save_start = time.time()
            self._save_response(response_batch)
            save_time = time.time() - save_start
            logger.info(f"⏱️  _save_response completed in {save_time:.3f}s")

            # Cleanup request file
            if not self.config.task_manager.debug:
                self.storage.delete(self.config.storage.get_batch_path("request.pt"))
                logger.info("Request file deleted")
    
    def _is_debug_mode_blocking(self) -> bool:
        """Check if debug mode should block processing."""
        return (
            self.config.task_manager.debug and
            self.storage.exists(self.config.storage.get_batch_path("request.pt")) and
            self.storage.exists(self.config.storage.get_batch_path("response.pt"))
        )
    
    def _check_checkpoint_priority(self) -> bool:
        """
        Check for newer checkpoint before processing tasks.
        
        Returns:
            True if a newer checkpoint was loaded
        """
        # Skip checkpoint priority check in debug mode
        if self.config.task_manager.debug:
            logger.debug("Debug mode: Skipping priority checkpoint check")
            return False
        
        try:
            latest_step = self.checkpoint_manager.get_latest_checkpoint_step()
            
            if not latest_step:
                return False
            
            if latest_step == self.checkpoint_manager.last_loaded_checkpoint_step:
                return False
            
            logger.info(
                f"CHECKPOINT PRIORITY: Loading newer checkpoint global_step_{latest_step} "
                f"before task processing"
            )
            
            return self.checkpoint_manager.check_and_load_new_checkpoint()
            
        except Exception as e:
            logger.error(f"Error during priority checkpoint check: {e}")
            return False
    
    def _load_task_batch(self) -> Optional[list]:
        """Load and validate task batch."""
        try:
            start_time = time.time()
            request_data = self.storage.load(
                self.config.storage.get_batch_path("request.pt"), "torch"
            )
            load_time = time.time() - start_time
            logger.info(f"Task batch loaded in {load_time:.3f}s")

            # Handle dict format with tasks key
            if isinstance(request_data, dict) and "tasks" in request_data:
                task_configs = request_data["tasks"]
            else:
                # Legacy format: direct list of tasks
                task_configs = request_data

            # Validate structure
            if not isinstance(task_configs, list) or (
                task_configs and not isinstance(task_configs[0], dict)
            ):
                logger.error(f"Invalid task config structure: {type(task_configs)}")
                self.storage.delete(self.config.storage.get_batch_path("request.pt"))
                return None
            
            # Log sample task IDs
            sample_ids = [
                task.get("task_id", task.get("id", "unknown"))
                for task in task_configs[:3]
            ]
            if sample_ids:
                suffix = "..." if len(task_configs) > 3 else ""
                logger.info(f"Sample task IDs: {sample_ids}{suffix}")
            
            return task_configs
            
        except Exception as e:
            logger.error(f"Error loading task batch: {e}")
            return None
    
    def _save_response(self, response_batch):
        """Save response batch to storage."""
        import time

        # Ensure old response is removed
        delete_start = time.time()
        self.storage.delete(self.config.storage.get_batch_path("response.pt"))
        delete_time = time.time() - delete_start
        logger.info(f"  ⏱️  Delete old response: {delete_time:.3f}s")

        # Save new response
        save_internal_start = time.time()

        # Use safetensors format if configured (9-12x faster for large tensors)
        format_type = "safetensors" if getattr(self.config.storage, 'use_safetensors', False) else "torch"

        self.storage.save(
            response_batch,
            self.config.storage.get_batch_path("response.pt"),
            format_type
        )
        save_internal_time = time.time() - save_internal_start
        logger.info(f"  ⏱️  Storage.save() (serialize + upload): {save_internal_time:.3f}s")

        logger.info(f"Response saved (response.pt, format={format_type})")
    
    def _cleanup_azure_temp_dir(self):
        """Azure-specific cleanup of temporary directories."""
        try:
            if hasattr(self.checkpoint_manager, 'downloaders') and self.checkpoint_manager.downloaders:
                logger.info("Triggering immediate temp_dir cleanup across all nodes...")
                import ray
                cleanup_futures = [
                    d.immediate_cleanup_all_checkpoints.remote()
                    for d in self.checkpoint_manager.downloaders
                ]
                ray.get(cleanup_futures, timeout=30)
                logger.info("Azure optimization: All nodes completed immediate temp_dir cleanup")
        except Exception as e:
            logger.error(f"Failed immediate temp_dir cleanup: {e}")
    
    def _perform_periodic_cleanup(self):
        """Perform periodic cleanup tasks."""
        if self.config.storage.backend != "azure":
            # Traditional cleanup for filesystem backend
            self.checkpoint_manager.cleanup_old_checkpoints()
            self._cleanup_old_validation_files()
        else:
            # Azure backend only cleans validation files
            self._cleanup_old_validation_files()
            logger.info("Azure backend: Skipped checkpoint cleanup (unlimited storage)")
    
    def _cleanup_old_validation_files(self):
        """Clean up old validation signal and completion files."""
        # Cleanup handled by storage retention policies
        pass
    
    def _create_distributed_downloaders_for_checkpoint_manager(self) -> Optional[list]:
        """
        Create distributed checkpoint downloaders with retry logic.
        
        This is used in the serial initialization path to ensure CheckpointManager
        has proper distributed downloaders for Azure backend.
        
        Returns:
            List of CheckpointDownloader Ray actors, or None if failed
        """
        import ray
        import time
        
        max_retries = 5
        retry_delay = 2.0  # seconds
        
        for attempt in range(max_retries):
            try:
                # Count nodes with checkpoint_downloader resource
                nodes = ray.nodes()
                gpu_nodes = [
                    n for n in nodes 
                    if n.get("Resources", {}).get("checkpoint_downloader", 0) > 0
                ]
                num_nodes = len(gpu_nodes)
                
                if num_nodes > 0:
                    from verl.communication.distributed_checkpoint_downloader import CheckpointDownloader
                    
                    downloaders = [
                        CheckpointDownloader.options(
                            resources={"checkpoint_downloader": 1}
                        ).remote(self.config)
                        for _ in range(num_nodes)
                    ]
                    logger.info(f"Successfully created {len(downloaders)} distributed checkpoint downloaders (attempt {attempt + 1})")
                    return downloaders
                else:
                    if attempt < max_retries - 1:
                        logger.warning(f"No nodes with checkpoint_downloader resource found (attempt {attempt + 1}/{max_retries}), retrying in {retry_delay}s...")
                        time.sleep(retry_delay)
                        continue
                    else:
                        logger.error("No nodes with checkpoint_downloader resource found after all retries")
                        return None
                        
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(f"Failed to create distributed downloaders (attempt {attempt + 1}/{max_retries}): {e}, retrying...")
                    time.sleep(retry_delay)
                    continue
                else:
                    logger.error(f"Failed to create distributed downloaders after all retries: {e}")
                    return None
        
        return None

    def run_standalone_evaluation(self, output_dir: str = ""):
        """
        Run evaluation directly without signal polling.

        This mode:
        - Uses model already loaded in vLLM workers (from worker.rollout.model.path)
        - Skips checkpoint polling entirely
        - Runs validation on val_dataloader once
        - Saves results to output_dir
        - Exits after completion

        Args:
            output_dir: Directory to save evaluation results
        """
        if not self.validation_adapter:
            raise ValueError(
                "Validation adapter not initialized. "
                "Ensure data.val_files is set in config."
            )

        # Wait for initialization to complete if needed
        if not self.initialized:
            logger.info("Waiting for initialization to complete...")
            self._wait_for_initialization()

        # Use output_dir for results (override save path temporarily)
        original_save_path = self.config.trainer.save_checkpoint_path
        if output_dir:
            self.config.trainer.save_checkpoint_path = output_dir

        try:
            logger.info("=" * 60)
            logger.info("EXECUTING STANDALONE EVALUATION")
            logger.info("=" * 60)

            # Execute validation directly (standalone=True skips signal file operations)
            self.validation_adapter.execute_validation(global_step=0, standalone=True)

            save_path = output_dir or original_save_path
            logger.info(f"Standalone evaluation completed. Results saved to: {save_path}")
        finally:
            # Restore original save path
            if output_dir:
                self.config.trainer.save_checkpoint_path = original_save_path

    def _wait_for_initialization(self):
        """Wait for parallel initialization to complete."""
        wait_count = 0
        while not self.initialized:
            wait_count += 1
            if wait_count % 10 == 0:
                logger.info(f"Still waiting for initialization... ({wait_count}s)")
            time.sleep(1)
        logger.info("Initialization complete, proceeding with evaluation")

    def shutdown(self):
        """Gracefully shutdown the orchestrator and all services."""
        logger.info("Shutting down RolloutOrchestrator...")

        # Shutdown parallel I/O manager
        if hasattr(self, 'parallel_io_manager'):
            self.parallel_io_manager.shutdown()

        # Shutdown initialization coordinator (only exists in legacy mode)
        if hasattr(self, 'init_coordinator') and self.init_coordinator:
            self.init_coordinator.shutdown()

        # Shutdown environment worker pool
        if hasattr(self, 'env_worker_pool') and self.env_worker_pool is not None:
            self.env_worker_pool.shutdown()

        logger.info("RolloutOrchestrator shutdown complete")
