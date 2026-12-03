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

"""Factory for creating rollout cluster components."""

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Any, List

import ray
from torchdata.stateful_dataloader import StatefulDataLoader

from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.trainer.config import PPOConfig
from verl.trainer.ray_trainer import ResourcePoolManager, Role
from verl.utils.tokenizer import get_processor, get_tokenizer
from verl.utils.logger import Tracker
from verl.utils.osworld import OSWorldTaskConfigDataset, collate_fn
from verl.workers.vllm_rollout_actor import vLLMRolloutActor

logger = logging.getLogger(__name__)


class RolloutClusterFactory:
    """Factory for creating and configuring rollout cluster components."""
    
    @staticmethod
    def create_resource_pool(config: PPOConfig) -> ResourcePoolManager:
        """
        Create and configure the resource pool for rollout workers.
        
        Args:
            config: PPO configuration
            
        Returns:
            Configured ResourcePoolManager
        """
        global_pool_id = "rollout_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
        }
        
        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec,
            mapping=mapping
        )
        resource_pool_manager.create_resource_pool()
        
        logger.info(f"Created resource pool with {config.trainer.nnodes} nodes, "
                   f"{config.trainer.n_gpus_per_node} GPUs per node")
        
        return resource_pool_manager
    
    @staticmethod
    def create_worker_group(config: PPOConfig, resource_pool_manager: ResourcePoolManager) -> tuple:
        """
        Create and spawn the rollout worker group.
        
        Args:
            config: PPO configuration
            resource_pool_manager: Resource pool manager
            
        Returns:
            tuple: (active_rollout_wg, original_wg) - Ray PR #45699 fix
        """
        # Get resource pool for rollout workers
        resource_pool = resource_pool_manager.get_resource_pool(Role.ActorRollout)
        
        # Calculate total GPUs
        num_gpus_for_rollout = config.trainer.n_gpus_per_node * config.trainer.nnodes
        
        # Create vLLM rollout workers for merged checkpoint architecture
        logger.info("Creating vLLMRolloutActor workers for merged checkpoint architecture")
        
        worker_cls_with_args = RayClassWithInitArgs(
            cls=vLLMRolloutActor,
            model_path=config.worker.actor.model.model_path,
            config=config.worker.rollout,
            tokenizer_path=config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
        )
        
        # Create the worker group
        rollout_wg = RayWorkerGroup(
            resource_pool=resource_pool,
            name="AsyncRolloutWorker",
            num_gpus=num_gpus_for_rollout,
            ray_cls_with_init=worker_cls_with_args,
        )
        
        # Spawn workers
        spawned_groups = rollout_wg.spawn(prefix_set={'rollout'})
        
        if 'rollout' not in spawned_groups:
            raise RuntimeError("Failed to spawn the 'rollout' worker group.")
        
        active_rollout_wg = spawned_groups['rollout']
        
        logger.info(f"{len(active_rollout_wg._workers)} vLLMRolloutActor workers started")
        
        # Test worker connectivity and ensure initialization is complete
        # This ray.get() call blocks until all workers finish their __init__
        # which ensures vLLM engines are fully initialized before proceeding
        try:
            worker_info = ray.get([w.get_worker_info.remote() for w in active_rollout_wg._workers])
            logger.info(f"Worker info: {worker_info[0] if worker_info else 'No workers'}")
            logger.info("vLLM rollout workers initialized and ready for checkpoint loading")
        except Exception as e:
            logger.warning(f"Warning: Could not get worker info: {e}")
            logger.info("Proceeding despite worker info retrieval failure")
        
        # Keep original worker group reference alive to prevent Ray's weak reference
        # garbage collection issue. See Ray PR #45699 for details.
        # https://github.com/ray-project/ray/pull/45699
        return active_rollout_wg, rollout_wg
    
    @staticmethod
    def create_data_components(config: PPOConfig) -> Dict[str, Any]:
        """
        Create tokenizer, processor, validation dataloader, and logger.
        
        Args:
            config: PPO configuration
            
        Returns:
            Dictionary containing:
                - tokenizer: PreTrainedTokenizer
                - processor: ProcessorMixin
                - val_dataloader: Optional[StatefulDataLoader]
                - logger: Optional[Tracker]
        """
        # Create tokenizer and processor
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        
        processor = get_processor(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        
        logger.info("Created tokenizer and processor")
        
        # Create validation dataloader if configured
        val_dataloader = None
        if hasattr(config.data, 'val_files') and config.data.val_files:
            val_dataset = OSWorldTaskConfigDataset(
                data_path=config.data.val_files,
                examples_dir=config.data.examples_dir
            )
            val_dataloader = StatefulDataLoader(
                dataset=val_dataset,
                batch_size=min(config.env.num_envs, len(val_dataset)),
                shuffle=False,
                num_workers=8,
                collate_fn=collate_fn,
                pin_memory=False,
                drop_last=False,
            )
            logger.info(f"Created validation dataloader with {len(val_dataset)} samples")
        else:
            logger.info("Validation disabled (no val_files configured)")
        
        # Create logger for validation metrics
        tracker_logger = None
        if val_dataloader is not None:
            tracker_logger = Tracker(loggers=config.trainer.logger, config=config.to_dict())
            logger.info(f"Created tracker with backends: {config.trainer.logger}")
        else:
            logger.info("Logger disabled (no validation dataloader)")
        
        return {
            'tokenizer': tokenizer,
            'processor': processor,
            'val_dataloader': val_dataloader,
            'logger': tracker_logger,
        }
    
    @staticmethod
    def log_configuration(config: PPOConfig):
        """
        Log the complete rollout configuration for debugging.
        
        Args:
            config: PPO configuration
        """
        logger.info("Complete Rollout Configuration:")
        logger.info(f"  Environment count: {config.env.num_envs}")
        logger.info(f"  Max environment steps: {config.env.max_steps}")
        logger.info(f"  Rollout workers (n): {config.worker.rollout.n}")
        logger.info(f"  Rollout batch size: {config.data.rollout_batch_size}")
        logger.info(f"  GPU memory utilization: {config.worker.rollout.gpu_memory_utilization}")
        logger.info(f"  Model path: {config.worker.actor.model.model_path}")
        logger.info(f"  Max prompt length: {config.data.max_prompt_length}")
        logger.info(f"  Separate cluster enabled: {config.algorithm.enable_separate_cluster}")
        logger.info(f"  Storage backend: {config.storage.backend}")
        
        if config.storage.backend == "filesystem":
            logger.info(f"  Filesystem storage path: {config.storage.filesystem.path}")
        elif config.storage.backend == "azure":
            logger.info(f"  Azure storage account: {config.storage.azure.storage_account}")
            logger.info(f"  Azure container: {config.storage.azure.container}")
        
        # Log performance monitoring configuration
        perf_config = config.performance_monitoring
        logger.info("Performance Monitoring Configuration:")
        if perf_config.enabled:
            logger.info(f"  Enabled: {perf_config.enabled}")
            logger.info(f"  Output directory: {perf_config.output_dir or 'timer_results (default)'}")
            logger.info("  Output format: JSON (timing only)")
        else:
            logger.info("  Disabled")
    
    # ===================================================================
    # Async Factory Methods for Parallel Initialization
    # ===================================================================
    
    @staticmethod
    async def create_worker_group_async(
        config: PPOConfig, 
        resource_pool_manager: ResourcePoolManager,
        executor: ThreadPoolExecutor
    ) -> tuple:
        """
        Create vLLM worker group asynchronously for parallel initialization.
        
        This method performs the expensive vLLM actor creation and initialization
        without blocking other parallel operations.
        
        Args:
            config: PPO configuration
            resource_pool_manager: Resource pool manager
            executor: Thread pool for async execution
            
        Returns:
            tuple: (active_rollout_wg, original_wg) - Ray PR #45699 fix
        """
        logger.info("Starting async vLLM worker group creation...")
        
        def _create_workers_sync():
            """Create workers in thread pool to avoid blocking async loop."""
            return RolloutClusterFactory.create_worker_group(config, resource_pool_manager)
        
        # Run the expensive worker creation in thread pool
        loop = asyncio.get_event_loop()
        worker_group_tuple = await loop.run_in_executor(executor, _create_workers_sync)
        
        # Unpack the tuple to get the active worker group for logging
        active_rollout_wg, original_wg = worker_group_tuple
        logger.info(f"Async vLLM worker group creation completed: {len(active_rollout_wg._workers)} workers")
        return worker_group_tuple
    
    @staticmethod  
    async def create_env_workers_async(
        config: PPOConfig,
        executor: ThreadPoolExecutor
    ) -> 'EnvWorkerPool':
        """
        Create environment worker pool asynchronously for parallel initialization.
        
        This method performs the expensive environment worker creation
        without blocking other parallel operations.
        
        Args:
            config: PPO configuration
            executor: Thread pool for async execution
            
        Returns:
            Fully initialized EnvWorkerPool
        """
        logger.info("Starting async environment worker creation...")
        
        def _create_env_workers_sync():
            """Create env workers in thread pool to avoid blocking async loop."""
            from verl.task_manager.services.env_worker_pool import EnvWorkerPool
            return EnvWorkerPool(config)
        
        # Run the expensive env worker creation in thread pool
        loop = asyncio.get_event_loop()
        env_worker_pool = await loop.run_in_executor(executor, _create_env_workers_sync)
        
        logger.info(f"Async environment worker creation completed: {len(env_worker_pool.workers)} workers")
        return env_worker_pool
    
    @staticmethod
    async def create_data_components_async(
        config: PPOConfig,
        executor: ThreadPoolExecutor
    ) -> Dict[str, Any]:
        """
        Create data components asynchronously for parallel initialization.
        
        This method creates tokenizer, processor, dataloader, and logger
        without blocking other parallel operations.
        
        Args:
            config: PPO configuration
            executor: Thread pool for async execution
            
        Returns:
            Dictionary with data components
        """
        logger.info("Starting async data components creation...")
        
        def _create_data_components_sync():
            """Create data components in thread pool to avoid blocking async loop."""
            return RolloutClusterFactory.create_data_components(config)
        
        # Run data component creation in thread pool
        loop = asyncio.get_event_loop()
        data_components = await loop.run_in_executor(executor, _create_data_components_sync)
        
        logger.info("Async data components creation completed")
        return data_components
    
    @staticmethod
    async def create_checkpoint_manager_async(
        config: PPOConfig,
        storage: 'Storage',
        worker_group: Optional[RayWorkerGroup],
        executor: ThreadPoolExecutor,
        distributed_downloaders: Optional[list] = None
    ) -> 'CheckpointManager':
        """
        Create checkpoint manager asynchronously for parallel initialization.
        
        Args:
            config: PPO configuration
            storage: Storage backend
            worker_group: Worker group for checkpoint loading (can be None initially)
            executor: Thread pool for async execution
            distributed_downloaders: Pre-created distributed downloaders (for parallel init)
            
        Returns:
            Initialized CheckpointManager
        """
        logger.info("Starting async checkpoint manager creation...")
        
        def _create_checkpoint_manager_sync():
            """Create checkpoint manager in thread pool."""
            from verl.task_manager.checkpoint_manager import CheckpointManager
            return CheckpointManager(config, storage, worker_group, distributed_downloaders)
        
        # Run checkpoint manager creation in thread pool
        loop = asyncio.get_event_loop()
        checkpoint_manager = await loop.run_in_executor(executor, _create_checkpoint_manager_sync)
        
        logger.info("Async checkpoint manager creation completed")
        return checkpoint_manager