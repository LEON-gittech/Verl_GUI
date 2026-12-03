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

"""Environment worker pool management service."""

import logging
import re
import time
from typing import List, Dict, Any, Optional, Tuple

import ray

from verl.trainer.config import PPOConfig
from verl.workers.env.env_worker import EnvWorker

logger = logging.getLogger(__name__)


class EnvWorkerPool:
    """
    Manages a pool of environment workers distributed across Ray cluster nodes.
    
    This service handles environment worker creation, distribution, and lifecycle
    management, ensuring workers are properly distributed across Docker-enabled nodes.
    """
    
    def __init__(self, config: PPOConfig):
        """
        Initialize EnvWorkerPool and create environment workers.

        Args:
            config: PPO configuration
        """
        self.config = config
        self.num_envs = config.env.num_envs
        self.max_steps = config.env.max_steps

        # Auto-compute minimum ready workers from config:
        # = num_rollout_gpus * micro_batch_size_per_device_for_experience
        num_rollout_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        micro_batch = config.worker.actor.micro_batch_size_per_device_for_experience
        self.min_ready_envs = num_rollout_gpus * micro_batch
        logger.info(
            f"min_ready_envs={self.min_ready_envs} "
            f"({num_rollout_gpus} GPUs × {micro_batch} micro_batch_size)"
        )

        # Initialize environment workers
        self.workers = self._initialize_env_workers()
        logger.info(f"EnvWorkerPool initialized with {len(self.workers)} workers")
    
    def _initialize_env_workers(self) -> List[ray.actor.ActorHandle]:
        """
        Initialize the pool of EnvWorker actors, distributing them across available nodes
        in a round-robin fashion.
        
        Returns:
            List of EnvWorker actor handles
        """
        logger.info(f"Initializing {self.num_envs} environment workers...")
        
        # Find Docker-enabled nodes
        docker_node_labels = self._get_docker_node_labels()
        
        if not docker_node_labels:
            raise RuntimeError(
                "No Docker-enabled nodes found with IP labels (e.g., 'docker:1.2.3.4'). "
                "Please check your ray start command and --resources argument."
            )
        
        logger.info(f"Found {len(docker_node_labels)} Docker-enabled nodes: {docker_node_labels}")
        
        # Create environment workers with round-robin distribution
        env_workers = []

        # Don't override runtime_env - inherit from global ray.init() which has:
        # - working_dir with OSWorld
        # - setup_script to install OSWorld package
        # - env_vars (TOKENIZERS_PARALLELISM, etc.)

        for i in range(self.num_envs):
            # Round-robin assignment of workers to nodes
            node_label = docker_node_labels[i % len(docker_node_labels)]
            worker = EnvWorker.options(
                resources={node_label: 1},
                name=f"env_worker_{i}",
                # No runtime_env override - inherit from global
            ).remote(
                worker_idx=i,
                max_steps=self.max_steps,
                config=self.config,
            )
            env_workers.append(worker)
            
        # Note: For Docker environments, actual container initialization happens on first reset()
        logger.info(f"Created {len(env_workers)} environment worker actors.")

        # Verify Ray actor references; returns only ready workers
        ready_workers = self._verify_actor_references(env_workers)

        return ready_workers
    
    def _get_docker_node_labels(self) -> List[str]:
        """
        Get list of Docker-enabled node resource labels.
        
        Returns:
            List of Docker node resource labels (e.g., ["docker:1.2.3.4", "docker:1.2.3.5"])
        """
        all_resources = ray.cluster_resources().keys()
        # The regex looks for resources like "docker:1.2.3.4"
        docker_node_labels = [
            r for r in all_resources 
            if re.match(r"^docker:\d+\.\d+\.\d+\.\d+$", r)
        ]
        return docker_node_labels
    
    def reset_batch(self, task_configs: List[Dict]) -> List[Dict]:
        """
        Reset a batch of environments with task configurations.
        
        Args:
            task_configs: List of task configurations
            
        Returns:
            List of reset outputs from environments
        """
        num_tasks = len(task_configs)
        if num_tasks > len(self.workers):
            raise ValueError(
                f"Not enough environment workers. Required: {num_tasks}, "
                f"Available: {len(self.workers)}"
            )
        
        # Reset environments in parallel
        futures = [
            worker.reset.remote(task_config)
            for worker, task_config in zip(self.workers[:num_tasks], task_configs)
        ]
        
        return ray.get(futures)
    
    def step_batch(
        self, 
        worker_indices: List[int], 
        actions: List[str]
    ) -> List[Dict]:
        """
        Execute a batch of actions in specified environments.
        
        Args:
            worker_indices: Indices of workers to use
            actions: List of action strings to execute
            
        Returns:
            List of step outputs from environments
        """
        if len(worker_indices) != len(actions):
            raise ValueError(
                f"Mismatch between worker indices ({len(worker_indices)}) "
                f"and actions ({len(actions)})"
            )
        
        # Execute actions in parallel
        futures = [
            self.workers[idx].step.remote(action)
            for idx, action in zip(worker_indices, actions)
        ]
        
        return ray.get(futures)
    
    def evaluate_batch(self, worker_indices: List[int]) -> List[Any]:
        """
        Evaluate a batch of environments.
        
        Args:
            worker_indices: Indices of workers to evaluate
            
        Returns:
            List of evaluation results
        """
        futures = [
            self.workers[idx].evaluate.remote()
            for idx in worker_indices
        ]
        
        return ray.get(futures)
    
    def get_history_messages_batch(self, worker_indices: List[int]) -> List[Any]:
        """
        Get history messages from a batch of environments.
        
        Args:
            worker_indices: Indices of workers to query
            
        Returns:
            List of history messages
        """
        futures = [
            self.workers[idx].get_history_messages.remote()
            for idx in worker_indices
        ]
        
        return ray.get(futures)
    
    def get_train_dict_batch(self, worker_indices: List[int]) -> List[Dict]:
        """
        Get training dictionaries from a batch of environments.
        
        Args:
            worker_indices: Indices of workers to query
            
        Returns:
            List of training dictionaries
        """
        futures = [
            self.workers[idx].get_train_dict.remote()
            for idx in worker_indices
        ]
        
        return ray.get(futures)
    
    def enable_performance_monitoring(
        self, 
        worker_idx: int, 
        task_id: str
    ) -> None:
        """
        Enable performance monitoring for a specific worker.
        
        Args:
            worker_idx: Index of worker to monitor
            task_id: Task ID for performance tracking
        """
        if worker_idx < len(self.workers):
            ray.get(self.workers[worker_idx].enable_performance_monitoring.remote(task_id))
            logger.info(f"Enabled performance monitoring on worker {worker_idx} for task {task_id}")
    
    def disable_performance_monitoring(self, worker_idx: int) -> None:
        """
        Disable performance monitoring for a specific worker.
        
        Args:
            worker_idx: Index of worker to stop monitoring
        """
        if worker_idx < len(self.workers):
            ray.get(self.workers[worker_idx].disable_performance_monitoring.remote())
            logger.info(f"Disabled performance monitoring on worker {worker_idx}")
    
    def get_train_dict_with_metrics(self, worker_idx: int) -> Dict:
        """
        Get training dictionary with performance metrics from a specific worker.
        
        Args:
            worker_idx: Index of worker to query
            
        Returns:
            Dictionary containing train_dict and performance_metrics
        """
        if worker_idx < len(self.workers):
            return ray.get(self.workers[worker_idx].get_train_dict_with_metrics.remote())
        return {"train_dict": {}, "performance_metrics": None}
    
    def get_worker_subset(self, num_workers: int) -> List[ray.actor.ActorHandle]:
        """
        Get a subset of workers.
        
        Args:
            num_workers: Number of workers to get
            
        Returns:
            List of worker handles
        """
        if num_workers > len(self.workers):
            raise ValueError(
                f"Requested {num_workers} workers but only {len(self.workers)} available"
            )
        return self.workers[:num_workers]
    
    def get_worker(self, idx: int) -> ray.actor.ActorHandle:
        """
        Get a specific worker by index.
        
        Args:
            idx: Worker index
            
        Returns:
            Worker actor handle
        """
        if idx >= len(self.workers):
            raise IndexError(f"Worker index {idx} out of range (0-{len(self.workers)-1})")
        return self.workers[idx]
    
    def get_pool_info(self) -> Dict:
        """
        Get information about the worker pool.
        
        Returns:
            Dictionary containing pool information
        """
        docker_nodes = self._get_docker_node_labels()
        return {
            "num_workers": len(self.workers),
            "num_envs_config": self.num_envs,
            "max_steps": self.max_steps,
            "docker_nodes": docker_nodes,
            "num_docker_nodes": len(docker_nodes),
        }
    
    def validate_capacity(
        self, 
        required_envs: int, 
        context: str = ""
    ) -> None:
        """
        Validate that the pool has sufficient capacity.
        
        Args:
            required_envs: Number of environments required
            context: Additional context for error message
            
        Raises:
            AssertionError: If insufficient capacity
        """
        if required_envs > len(self.workers):
            error_msg = (
                f"Insufficient environment workers{' for ' + context if context else ''}. "
                f"Required: {required_envs}, Available: {len(self.workers)}. "
                f"Please update env.num_envs to at least {required_envs} in your configuration."
            )
            logger.error(error_msg)
            raise AssertionError(error_msg)
    
    def shutdown(self):
        """
        Shutdown all environment workers.
        
        This should be called when the pool is no longer needed to ensure
        proper cleanup of resources.
        """
        logger.info("Shutting down environment worker pool...")
        for worker in self.workers:
            try:
                ray.kill(worker)
            except Exception as e:
                logger.warning(f"Error shutting down worker: {e}")
        logger.info("Environment worker pool shutdown complete")
    
    def _verify_actor_references(self, env_workers: List[ray.actor.ActorHandle]) -> List[ray.actor.ActorHandle]:
        """
        Verify Ray actor references using ray.wait() with threshold-based early completion.

        Fires get_worker_info.remote() on all workers simultaneously, then collects
        results via ray.wait(). Once min_ready_envs workers are verified, stops
        waiting and returns only the ready workers.

        Returns:
            List of verified, ready worker handles (sorted by original index).

        Raises:
            RuntimeError: If fewer than min_ready_envs workers become ready.
        """
        logger.info(
            f"Verifying {len(env_workers)} actor references "
            f"(min_ready_envs={self.min_ready_envs})..."
        )

        timeout_seconds = self.config.initialization.timeout_seconds
        deadline = time.time() + timeout_seconds

        # Fire verification calls on ALL workers at once
        future_to_idx = {}
        for i, worker in enumerate(env_workers):
            try:
                future = worker.get_worker_info.remote()
                future_to_idx[future] = i
            except Exception as e:
                logger.error(f"Worker {i}: Failed to submit verification call - {e}")

        pending = list(future_to_idx.keys())
        ready_indices = []
        failed_indices = []

        while pending and len(ready_indices) < len(env_workers):
            # Check if we already have enough and can stop early
            if len(ready_indices) >= self.min_ready_envs:
                logger.info(
                    f"Reached min_ready_envs threshold ({len(ready_indices)}/{self.min_ready_envs}), "
                    f"stopping early with {len(pending)} workers still pending"
                )
                # Cancel remaining pending futures
                for f in pending:
                    ray.cancel(f, force=True)
                break

            remaining_time = deadline - time.time()
            if remaining_time <= 0:
                logger.warning(
                    f"Verification timeout ({timeout_seconds}s) reached with "
                    f"{len(ready_indices)} ready, {len(pending)} still pending"
                )
                # Cancel remaining pending futures
                for f in pending:
                    ray.cancel(f, force=True)
                break

            # Wait for at least one result, with bounded timeout
            wait_timeout = min(remaining_time, 30.0)
            newly_ready, pending = ray.wait(pending, num_returns=1, timeout=wait_timeout)

            for future in newly_ready:
                idx = future_to_idx[future]
                try:
                    ray.get(future)
                    ready_indices.append(idx)
                except Exception as e:
                    logger.error(f"Worker {idx}: Verification failed - {e}")
                    failed_indices.append(idx)

        # Also mark any still-pending workers as not ready
        for future in pending:
            idx = future_to_idx[future]
            failed_indices.append(idx)

        ready_indices.sort()

        logger.info(
            f"Verification complete: {len(ready_indices)}/{len(env_workers)} ready "
            f"(min_required: {self.min_ready_envs})"
        )
        if failed_indices:
            logger.warning(f"Dropped {len(failed_indices)} workers: indices {failed_indices}")

        if len(ready_indices) < self.min_ready_envs:
            raise RuntimeError(
                f"Only {len(ready_indices)} env workers ready, but "
                f"min_ready_envs={self.min_ready_envs} required "
                f"({self.config.trainer.n_gpus_per_node}*{self.config.trainer.nnodes} GPUs × "
                f"{self.config.worker.actor.micro_batch_size_per_device_for_experience} micro_batch). "
                f"Failed workers: {failed_indices}"
            )

        return [env_workers[i] for i in ready_indices]