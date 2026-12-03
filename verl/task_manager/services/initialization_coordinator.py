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

"""True parallel initialization coordinator for rollout cluster components."""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any

import ray

from verl.communication.storage import Storage
from verl.factories.rollout_factory import RolloutClusterFactory
from verl.task_manager.core.component_bundle import ComponentBundle
from verl.trainer.config import PPOConfig
from verl.trainer.ray_trainer import ResourcePoolManager

logger = logging.getLogger(__name__)


class InitializationState(Enum):
    """State of initialization process."""
    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    READY = "ready"
    FAILED = "failed"


@dataclass
class InitializationStatus:
    """Status tracking for initialization components."""
    checkpoint: InitializationState = InitializationState.NOT_STARTED
    vllm_actors: InitializationState = InitializationState.NOT_STARTED
    env_workers: InitializationState = InitializationState.NOT_STARTED
    checkpoint_error: Optional[str] = None
    vllm_error: Optional[str] = None
    env_error: Optional[str] = None
    checkpoint_step: Optional[int] = None
    start_time: float = 0
    checkpoint_time: float = 0
    vllm_time: float = 0
    env_time: float = 0
    data_components_time: float = 0


class InitializationCoordinator:
    """
    True parallel initialization coordinator for rollout cluster components.
    
    This coordinator performs actual component creation in parallel, utilizing
    orthogonal resources:
    - vLLM actors: GPU memory and compute
    - Environment workers: CPU cores and Docker containers  
    - Checkpoint download: Network I/O and storage bandwidth
    - Data components: CPU for tokenizer/processor loading
    
    Expected improvement: 30-40% reduction in startup time.
    """
    
    def __init__(
        self,
        config: PPOConfig,
        resource_pool_manager: ResourcePoolManager,
        storage: Storage,
    ):
        """
        Initialize the coordinator with minimal dependencies.
        
        Args:
            config: PPO configuration
            resource_pool_manager: Ray resource pool manager
            storage: Storage backend for checkpoint operations
        """
        self.config = config
        self.resource_pool_manager = resource_pool_manager
        self.storage = storage
        self.factory = RolloutClusterFactory()
        
        self.status = InitializationStatus()
        self.executor = ThreadPoolExecutor(max_workers=4)  # 4 parallel operations
        
        # Check if parallel initialization is enabled
        init_config = getattr(config, "initialization", None)
        self.parallel_init_enabled = getattr(init_config, "parallel_enabled", False) if init_config else False
        self.timeout_seconds = getattr(init_config, "timeout_seconds", 180) if init_config else 180
        
        # Pre-create distributed downloaders for Azure backend (lightweight, no dependencies)
        self.distributed_downloaders = []
        if config.storage.backend == "azure" and self.parallel_init_enabled:
            self.distributed_downloaders = self._create_distributed_downloaders()
        
        logger.info(
            f"InitializationCoordinator created for true parallel component creation "
            f"(parallel_init={'enabled' if self.parallel_init_enabled else 'disabled'})"
        )
    
    async def create_all_components_parallel(self) -> Optional[ComponentBundle]:
        """
        Create all rollout cluster components in true parallel.
        
        This is the main entry point that performs actual component creation
        using orthogonal resources for maximum efficiency.
        
        Returns:
            ComponentBundle with all initialized components, or None if failed
        """
        if not self.parallel_init_enabled:
            logger.info("Parallel initialization disabled, using serial creation")
            return await self._create_components_serial()
        
        logger.info("Starting true parallel component creation...")
        return await self._create_components_parallel()
    
    async def _create_components_serial(self) -> Optional[ComponentBundle]:
        """
        Serial component creation - fallback behavior.
        
        Returns:
            ComponentBundle with components, or None if failed
        """
        logger.info("Creating components serially...")
        self.status.start_time = time.time()
        
        try:
            # Step 1: Create vLLM workers (expensive - 10-30s)
            vllm_start = time.time()
            active_rollout_wg, original_wg = self.factory.create_worker_group(self.config, self.resource_pool_manager)
            self.status.vllm_time = time.time() - vllm_start
            
            # Step 2: Create environment workers (expensive - 5-10s)
            env_start = time.time()  
            env_worker_pool = await self.factory.create_env_workers_async(self.config, self.executor)
            self.status.env_time = time.time() - env_start
            
            # Step 3: Create data components (moderate - 2-5s)
            data_start = time.time()
            data_components = self.factory.create_data_components(self.config)
            data_time = time.time() - data_start
            
            # Step 4: Create checkpoint manager and download (expensive - 30-60s)
            checkpoint_start = time.time()
            checkpoint_manager = await self.factory.create_checkpoint_manager_async(
                self.config, self.storage, active_rollout_wg, self.executor
            )
            # Download and load checkpoint if available
            checkpoint_step = checkpoint_manager.discover_and_download_latest_checkpoint()
            if checkpoint_step:
                checkpoint_manager.load_checkpoint_into_workers(checkpoint_step)
            self.status.checkpoint_time = time.time() - checkpoint_start
            self.status.checkpoint_step = checkpoint_step
            
            # Create component bundle
            total_time = time.time() - self.status.start_time
            bundle = ComponentBundle(
                rollout_worker_group=active_rollout_wg,
                env_worker_pool=env_worker_pool,
                checkpoint_manager=checkpoint_manager,
                data_components=data_components,
                initialization_time_seconds=total_time,
                original_worker_group=original_wg,  # Store original reference for Ray PR #45699
                checkpoint_step=checkpoint_step,
                vllm_creation_time=self.status.vllm_time,
                env_creation_time=self.status.env_time,
                checkpoint_download_time=self.status.checkpoint_time,
                data_components_time=data_time,
            )
            
            logger.info(f"Serial component creation completed in {total_time:.1f}s")
            return bundle
            
        except Exception as e:
            logger.error(f"Serial component creation failed: {e}", exc_info=True)
            return None
    
    async def _create_components_parallel(self) -> Optional[ComponentBundle]:
        """
        True parallel component creation using orthogonal resources.

        This method runs expensive operations in parallel:
        1. vLLM actor creation (GPU memory/compute)
        2. Environment worker creation (CPU/Docker)
        3. Checkpoint download (Network I/O)
        4. Data component creation (CPU/tokenizer)

        Returns:
            ComponentBundle with components, or None if failed
        """
        logger.info("Starting true parallel component creation...")
        self.status.start_time = time.time()

        try:
            # Phase 1: Start all creation operations in parallel
            logger.info("Phase 1: Starting parallel component creation...")

            # Create tasks with names for better tracking
            task_info = [
                ("vLLM Workers", self._create_vllm_workers_parallel()),
                ("Environment Workers", self._create_env_workers_parallel()),
                ("Data Components", self._create_data_components_parallel()),
                ("Checkpoint Download", self._discover_and_download_checkpoint_parallel()),
            ]
            
            tasks = []
            for name, coro in task_info:
                task = asyncio.create_task(coro, name=name)
                tasks.append(task)
                logger.info(f"Started parallel creation task: {name}")
            
            # Wait for all Phase 1 operations with timeout and progress monitoring
            try:
                logger.info(f"Waiting for {len(tasks)} parallel tasks to complete (timeout: {self.timeout_seconds}s)...")
                
                # Use asyncio.wait instead of asyncio.gather for better timeout handling
                done, pending = await asyncio.wait_for(
                    asyncio.wait(tasks, return_when=asyncio.ALL_COMPLETED),
                    timeout=self.timeout_seconds
                )
                
                # Collect results from completed tasks
                results = []
                for task in tasks:
                    if task in done:
                        try:
                            result = task.result()
                            results.append(result)
                            logger.info(f"✅ Task '{task.get_name()}' completed successfully")
                        except Exception as e:
                            results.append(e)
                            logger.error(f"❌ Task '{task.get_name()}' failed: {e}")
                    else:
                        # This shouldn't happen if ALL_COMPLETED worked
                        results.append(RuntimeError(f"Task {task.get_name()} not completed"))
                        logger.error(f"❌ Task '{task.get_name()}' not completed")
                
            except asyncio.TimeoutError:
                # Log which tasks are still pending
                pending_tasks = [task for task in tasks if not task.done()]
                completed_tasks = [task for task in tasks if task.done()]
                
                logger.error(f"TIMEOUT ANALYSIS after {self.timeout_seconds}s:")
                logger.error(f"  Completed tasks: {len(completed_tasks)}/{len(tasks)}")
                logger.error(f"  Pending tasks: {len(pending_tasks)}")
                
                for task in completed_tasks:
                    duration = time.time() - self.status.start_time
                    logger.info(f"  ✅ {task.get_name()}: COMPLETED (took ≤{duration:.1f}s)")
                
                for task in pending_tasks:
                    logger.error(f"  ⏱️  {task.get_name()}: STILL RUNNING (>180s)")
                
                # Cancel pending tasks
                for task in pending_tasks:
                    task.cancel()
                    logger.warning(f"Cancelled pending task: {task.get_name()}")
                
                return None
            
            # Check for exceptions in parallel tasks
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Parallel creation task {i} failed: {result}")
                    return None

            # Unpack results: [vllm_result, env_worker_pool, data_components, checkpoint_step]
            vllm_result, env_worker_pool, data_components, checkpoint_step = results

            # Unpack vLLM result - returns a tuple (active_wg, original_wg)
            active_rollout_wg, original_wg = vllm_result
            
            # Phase 2: Create checkpoint manager and load checkpoint if available
            logger.info("Phase 2: Creating checkpoint manager and loading checkpoint...")
            checkpoint_start = time.time()
            
            # Create checkpoint manager with pre-created distributed downloaders
            checkpoint_manager = await self.factory.create_checkpoint_manager_async(
                self.config, self.storage, active_rollout_wg, self.executor,
                distributed_downloaders=self.distributed_downloaders
            )
            
            # Load checkpoint into workers if we have both checkpoint and workers
            if checkpoint_step and active_rollout_wg:
                success = checkpoint_manager.load_checkpoint_into_workers(checkpoint_step)
                if not success:
                    logger.error("Failed to load checkpoint into workers")
                    checkpoint_step = None
            
            checkpoint_load_time = time.time() - checkpoint_start
            logger.info(f"Phase 2 completed in {checkpoint_load_time:.1f}s")
            
            # Create component bundle with timing information
            total_time = time.time() - self.status.start_time
            bundle = ComponentBundle(
                rollout_worker_group=active_rollout_wg,
                env_worker_pool=env_worker_pool,
                checkpoint_manager=checkpoint_manager,
                data_components=data_components,
                initialization_time_seconds=total_time,
                original_worker_group=original_wg,  # Store original reference for Ray PR #45699
                checkpoint_step=checkpoint_step,
                vllm_creation_time=self.status.vllm_time,
                env_creation_time=self.status.env_time,
                checkpoint_download_time=self.status.checkpoint_time,
                data_components_time=self.status.data_components_time,
                distributed_downloaders=self.distributed_downloaders,
            )
            
            # Validate the bundle
            if not bundle.validate_components():
                logger.error("Component bundle validation failed")
                return None
            
            # Log parallel efficiency
            timing_summary = bundle.get_timing_summary()
            logger.info(
                f"Parallel creation completed in {total_time:.1f}s "
                f"(efficiency: {timing_summary['parallel_efficiency']:.2%})"
            )
            logger.info(f"Timing breakdown: {timing_summary}")
            
            return bundle
            
        except Exception as e:
            logger.error(f"Parallel component creation failed: {e}", exc_info=True)
            return None
    
    async def _create_vllm_workers_parallel(self):
        """Create vLLM workers in parallel (GPU-bound operation)."""
        logger.info("🚀 Starting vLLM worker creation (GPU-bound)...")
        start_time = time.time()
        
        try:
            self.status.vllm_actors = InitializationState.IN_PROGRESS
            
            # Add progress logging for long operation (typical: 130s for UI-TARS-7B)
            progress_task = asyncio.create_task(
                self._log_progress("vLLM Workers", start_time, expected_duration=200.0)
            )
            
            try:
                # Use async factory method for parallel execution - returns tuple (active_wg, original_wg)
                worker_group_tuple = await self.factory.create_worker_group_async(
                    self.config, self.resource_pool_manager, self.executor
                )
            finally:
                progress_task.cancel()
            
            self.status.vllm_time = time.time() - start_time
            self.status.vllm_actors = InitializationState.READY
            
            # Get active worker group from tuple for logging
            active_wg, _ = worker_group_tuple
            logger.info(f"✅ vLLM workers created successfully in {self.status.vllm_time:.1f}s ({len(active_wg._workers)} workers)")
            return worker_group_tuple  # Return the full tuple for proper reference keeping
            
        except Exception as e:
            logger.error(f"❌ vLLM worker creation failed after {time.time() - start_time:.1f}s: {e}", exc_info=True)
            self.status.vllm_actors = InitializationState.FAILED
            self.status.vllm_error = str(e)
            self.status.vllm_time = time.time() - start_time
            raise
    
    async def _log_progress(self, component_name: str, start_time: float, expected_duration: float):
        """Log periodic progress updates for long-running operations."""
        try:
            while True:
                elapsed = time.time() - start_time
                progress_pct = min(100.0, (elapsed / expected_duration) * 100)
                
                if elapsed > expected_duration:
                    logger.warning(f"📊 {component_name}: {elapsed:.0f}s elapsed (>{expected_duration:.0f}s expected) - still running...")
                else:
                    logger.info(f"📊 {component_name}: {elapsed:.0f}s elapsed ({progress_pct:.0f}% of expected {expected_duration:.0f}s)")
                
                await asyncio.sleep(10.0)  # Log every 10 seconds
        except asyncio.CancelledError:
            # Task completed, log final status
            elapsed = time.time() - start_time
            logger.info(f"📊 {component_name}: Completed after {elapsed:.1f}s")
    
    async def _create_env_workers_parallel(self):
        """Create environment workers in parallel (CPU/Docker-bound operation).""" 
        logger.info("🐳 Starting environment worker creation (CPU/Docker-bound)...")
        start_time = time.time()
        
        try:
            self.status.env_workers = InitializationState.IN_PROGRESS
            
            # Add progress logging for Docker container startup (typical: 16s)
            progress_task = asyncio.create_task(
                self._log_progress("Environment Workers", start_time, expected_duration=16.0)
            )
            
            try:
                # Use async factory method for parallel execution
                env_worker_pool = await self.factory.create_env_workers_async(
                    self.config, self.executor
                )
            finally:
                progress_task.cancel()
            
            self.status.env_time = time.time() - start_time
            self.status.env_workers = InitializationState.READY
            
            logger.info(f"✅ Environment workers created successfully in {self.status.env_time:.1f}s")
            return env_worker_pool
            
        except Exception as e:
            logger.error(f"❌ Environment worker creation failed after {time.time() - start_time:.1f}s: {e}", exc_info=True)
            self.status.env_workers = InitializationState.FAILED
            self.status.env_error = str(e)
            self.status.env_time = time.time() - start_time
            raise
    
    async def _create_data_components_parallel(self):
        """Create data components in parallel (CPU-bound operation)."""
        logger.info("🔧 Starting data components creation (CPU-bound)...")
        start_time = time.time()
        
        try:
            # Add progress logging for tokenizer/processor loading (typical: 10s)
            progress_task = asyncio.create_task(
                self._log_progress("Data Components", start_time, expected_duration=10.0)
            )
            
            try:
                # Use async factory method for parallel execution  
                data_components = await self.factory.create_data_components_async(
                    self.config, self.executor
                )
            finally:
                progress_task.cancel()
            
            self.status.data_components_time = time.time() - start_time
            
            logger.info(f"✅ Data components created successfully in {self.status.data_components_time:.1f}s")
            return data_components
            
        except Exception as e:
            logger.error(f"❌ Data components creation failed after {time.time() - start_time:.1f}s: {e}", exc_info=True)
            self.status.data_components_time = time.time() - start_time
            raise
    
    async def _discover_and_download_checkpoint_parallel(self):
        """Discover and download checkpoint in parallel (I/O-bound operation)."""
        logger.info("💾 Starting checkpoint discovery and download (I/O-bound)...")
        start_time = time.time()
        
        try:
            self.status.checkpoint = InitializationState.IN_PROGRESS
            
            # Add progress logging for network download (typical: 30s with distributed download)
            progress_task = asyncio.create_task(
                self._log_progress("Checkpoint Download", start_time, expected_duration=30.0)
            )
            
            try:
                # Step 1: Discover latest checkpoint (lightweight operation)
                from verl.task_manager.checkpoint_manager import CheckpointManager
                
                # Create minimal checkpoint manager just for discovery
                # Pass existing downloaders to avoid creating duplicates (resource leak)
                temp_checkpoint_manager = CheckpointManager(self.config, self.storage, None, self.distributed_downloaders)
                
                # Quick discovery of latest checkpoint step
                loop = asyncio.get_event_loop()
                latest_step = await loop.run_in_executor(
                    self.executor,
                    temp_checkpoint_manager.get_latest_checkpoint_step
                )
                
                checkpoint_step = None
                if latest_step:
                    logger.info(f"Found checkpoint at step {latest_step}, initiating distributed download...")
                    
                    # Step 2: Use pre-created distributed downloaders for parallel download
                    if self.distributed_downloaders:
                        checkpoint_name = f"global_step_{latest_step}_merged"
                        
                        # Trigger parallel download across all nodes
                        download_futures = [
                            d.download_merged_checkpoint.remote(checkpoint_name)
                            for d in self.distributed_downloaders
                        ]
                        
                        # Wait for all nodes to complete download
                        try:
                            download_results = await asyncio.wait_for(
                                loop.run_in_executor(
                                    self.executor,
                                    lambda: ray.get(download_futures, timeout=60)
                                ),
                                timeout=70  # Extra buffer for ray.get
                            )
                            
                            # All nodes downloaded successfully
                            checkpoint_step = latest_step
                            logger.info(f"Distributed download completed on {len(download_results)} nodes")
                            
                        except Exception as e:
                            logger.error(f"Distributed download failed: {e}")
                            # Fall back to single-node download
                            logger.info("Falling back to single-node download...")
                            checkpoint_step = await loop.run_in_executor(
                                self.executor,
                                temp_checkpoint_manager.discover_and_download_latest_checkpoint
                            )
                    else:
                        # No distributed downloaders, use traditional single-node download
                        logger.info("No distributed downloaders available, using single-node download")
                        checkpoint_step = await loop.run_in_executor(
                            self.executor,
                            temp_checkpoint_manager.discover_and_download_latest_checkpoint
                        )
                else:
                    logger.info("No checkpoint available to download")
                    
            finally:
                progress_task.cancel()
            
            self.status.checkpoint_time = time.time() - start_time
            self.status.checkpoint_step = checkpoint_step
            self.status.checkpoint = InitializationState.READY
            
            if checkpoint_step:
                logger.info(f"✅ Checkpoint downloaded successfully in {self.status.checkpoint_time:.1f}s (step {checkpoint_step})")
            else:
                logger.info(f"✅ No checkpoint available (checked in {self.status.checkpoint_time:.1f}s)")
            
            return checkpoint_step
            
        except Exception as e:
            logger.error(f"❌ Checkpoint discovery/download failed after {time.time() - start_time:.1f}s: {e}", exc_info=True)
            self.status.checkpoint = InitializationState.FAILED
            self.status.checkpoint_error = str(e)
            self.status.checkpoint_time = time.time() - start_time
            raise
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get current initialization status.
        
        Returns:
            Dictionary with initialization status details
        """
        return {
            "checkpoint": self.status.checkpoint.value,
            "vllm_actors": self.status.vllm_actors.value,
            "env_workers": self.status.env_workers.value,
            "checkpoint_step": self.status.checkpoint_step,
            "timings": {
                "total": time.time() - self.status.start_time if self.status.start_time else 0,
                "checkpoint": self.status.checkpoint_time,
                "vllm": self.status.vllm_time,
                "env": self.status.env_time,
                "data_components": self.status.data_components_time,
            },
            "errors": {
                "checkpoint": self.status.checkpoint_error,
                "vllm": self.status.vllm_error,
                "env": self.status.env_error,
            }
        }
    
    def _create_distributed_downloaders(self) -> list:
        """
        Create distributed checkpoint downloaders early for parallel download.
        
        These are lightweight Ray actors that don't depend on vLLM or other components.
        They can be created early and used for truly parallel checkpoint downloading.
        
        Returns:
            List of CheckpointDownloader Ray actors
        """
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
                logger.info(f"Pre-created {len(downloaders)} distributed checkpoint downloaders for parallel download")
                return downloaders
            else:
                logger.warning("No nodes with checkpoint_downloader resource found for distributed download")
                return []
                
        except Exception as e:
            logger.warning(f"Failed to create distributed downloaders: {e}")
            return []
    
    def shutdown(self):
        """Shutdown the coordinator and cleanup resources."""
        logger.info("Shutting down InitializationCoordinator...")
        self.executor.shutdown(wait=False)
