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

"""K-round batch processing service for handling large batches."""

import logging
from typing import List, Dict, Tuple, Optional, Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from verl.task_manager.services.rollout_service import RolloutService

import torch
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.trainer.config import PPOConfig

logger = logging.getLogger(__name__)


class KRoundProcessor:
    """
    Handles K-round batch processing when batch size exceeds cluster capacity.
    
    This service enables processing of large batches by splitting them into K rounds,
    where each round processes a subset that fits within the cluster's capacity.
    """
    
    
    def __init__(self, config: PPOConfig, num_rollout_workers: int):
        """
        Initialize KRoundProcessor.
        
        Args:
            config: PPO configuration
            num_rollout_workers: Number of rollout workers (GPUs)
        """
        self.config = config
        self.num_rollout_workers = num_rollout_workers
        self.micro_batch_size = config.worker.actor.micro_batch_size_per_device_for_experience
        self.cluster_capacity = num_rollout_workers * self.micro_batch_size
        
        logger.info(
            f"KRoundProcessor initialized: cluster_capacity={self.cluster_capacity} "
            f"({num_rollout_workers} workers × {self.micro_batch_size} micro_batch_size)"
        )
    
    def calculate_k_round_params(
        self, 
        batch_size: int, 
        rollout_n: int = 1
    ) -> Tuple[bool, int, List[List[Tuple[int, int]]], int]:
        """
        Calculate K-round processing parameters for batch processing.
        Now supports splitting task rollouts across rounds for better GPU utilization.
        
        Args:
            batch_size: Number of tasks to process
            rollout_n: Number of rollouts per task (default 1 for validation)
            
        Returns:
            Tuple of (needs_k_round, K, round_assignments, cluster_capacity)
            where round_assignments[round_idx] = [(task_idx, rollout_idx), ...]
        """
        total_envs_needed = batch_size * rollout_n
        
        if total_envs_needed <= self.cluster_capacity:
            # Single round processing - all tasks with all rollouts
            assignments = [[(task_idx, rollout_idx) 
                           for task_idx in range(batch_size) 
                           for rollout_idx in range(rollout_n)]]
            return False, 1, assignments, self.cluster_capacity
        
        # K-round processing with optimal GPU utilization
        # Create flat list of all (task_idx, rollout_idx) pairs
        all_rollouts = [(task_idx, rollout_idx) 
                        for task_idx in range(batch_size) 
                        for rollout_idx in range(rollout_n)]
        
        # Distribute rollouts across rounds to maximize GPU utilization
        K = (total_envs_needed + self.cluster_capacity - 1) // self.cluster_capacity
        round_assignments = []
        
        for round_idx in range(K):
            start_idx = round_idx * self.cluster_capacity
            end_idx = min(start_idx + self.cluster_capacity, total_envs_needed)
            round_rollouts = all_rollouts[start_idx:end_idx]
            round_assignments.append(round_rollouts)
        
        # Log utilization statistics
        utilization_rates = [len(r) / self.cluster_capacity * 100 for r in round_assignments]
        logger.info(
            f"K-round processing with enhanced utilization: K={K}, "
            f"{batch_size} tasks × {rollout_n} rollouts = {total_envs_needed} environments, "
            f"GPU utilization per round: {[f'{u:.1f}%' for u in utilization_rates]}"
        )
        
        # Check if any tasks are split across rounds
        task_round_map = {}
        for round_idx, assignments in enumerate(round_assignments):
            for task_idx, _ in assignments:
                if task_idx not in task_round_map:
                    task_round_map[task_idx] = []
                task_round_map[task_idx].append(round_idx)
        
        split_tasks = [task for task, rounds in task_round_map.items() if len(rounds) > 1]
        if split_tasks:
            logger.info(f"{len(split_tasks)} tasks will have rollouts split across multiple rounds")
        
        return True, K, round_assignments, self.cluster_capacity
    
    def process_in_k_rounds(
        self,
        task_configs: List[Dict],
        rollout_service: 'RolloutService',  # Pass service instance directly
        rollout_n: int = 1,
        sync_shapes: bool = True,
        performance_logger: Optional[Any] = None,
        mode: str = 'training'
    ) -> DataProto:
        """
        Process a batch of tasks in K rounds.
        Now supports splitting task rollouts across rounds for optimal GPU utilization.
        
        Args:
            task_configs: List of task configurations
            rollout_service: RolloutService instance for processing rounds
            rollout_n: Number of rollouts per task
            sync_shapes: Whether to synchronize tensor shapes across rounds
            performance_logger: Optional performance logger
            mode: Processing mode ('training' or 'validation')
            
        Returns:
            Aggregated DataProto containing results from all rounds
        """
        batch_size = len(task_configs)
        needs_k_round, K, round_assignments, _ = self.calculate_k_round_params(batch_size, rollout_n)
        
        if not needs_k_round:
            # Single round processing: expand each task to the specified rollout count deterministically
            logger.info(f"Single-round mode: processing {batch_size} tasks with {rollout_n} rollouts each")

            if performance_logger:
                performance_logger.metadata["batch_id"] = "round_0"

            expanded_task_configs = []
            for task in task_configs:
                for _ in range(rollout_n):
                    expanded_task_configs.append(task)

            result = rollout_service._execute_single_round(expanded_task_configs, 0, performance_logger, mode)

            # Ensure non_tensor_batch values are numpy arrays for consistency
            if result.non_tensor_batch:
                for key, value in result.non_tensor_batch.items():
                    if isinstance(value, list):
                        result.non_tensor_batch[key] = np.array(value, dtype=object)

            return result
        
        # K-round processing with optimal GPU utilization
        logger.info(f"K-round mode: processing {batch_size} tasks in {K} rounds")
        all_round_results = []
        
        for round_idx in range(K):
            round_rollouts = round_assignments[round_idx]
            
            if not round_rollouts:
                continue
            
            # Create expanded task configs for this round directly
            expanded_round_configs = [task_configs[task_idx] for (task_idx, _rollout_idx) in round_rollouts]
            
            # Set metadata for performance monitoring
            if performance_logger:
                performance_logger.metadata["batch_id"] = f"round_{round_idx}"
            
            logger.info(
                f"Processing round {round_idx + 1}/{K}: {len(round_rollouts)} environments"
            )
            
            # Process this round
            round_result = rollout_service._execute_single_round(
                expanded_round_configs, round_idx, performance_logger, mode
            )
            
            # Store results for aggregation
            all_round_results.append(round_result)
        
        # Aggregate all rounds into single DataProto
        logger.info(f"Aggregating {K} rounds of results...")
        
        # Sync tensor shapes across rounds if enabled (for dynamic padding)
        # Detect stepwise mode - skip sync for nested list structures
        is_stepwise = all_round_results[0].meta_info.get("use_stepwise_logprob", False) if all_round_results else False

        if is_stepwise:
            logger.info("Stepwise mode detected - skipping tensor shape sync (nested list structure)")
        elif sync_shapes and self.config.worker.rollout.enable_dynamic_padding:
            logger.info("Dynamic padding enabled - synchronizing tensor shapes across rounds...")
            from verl.utils.torch_functional import sync_dataproto_tensor_shapes
            pad_token_id = getattr(self, "pad_token_id", 0)
            all_round_results = sync_dataproto_tensor_shapes(all_round_results, pad_token_id)
        else:
            logger.info("Fixed padding mode or sync disabled - no cross-round tensor sync needed")
        
        # Aggregate results using simple concatenation (order is preserved)
        final_result = self._aggregate_with_round_assignments(
            all_round_results, task_configs, rollout_n, round_assignments
        )
        return final_result
    
    def set_tokenizer(self, tokenizer):
        """
        Set tokenizer for determining pad token ID.

        Args:
            tokenizer: Tokenizer to use for padding
        """
        self.pad_token_id = getattr(tokenizer, "pad_token_id", 0)

    def _aggregate_with_round_assignments(
        self,
        all_round_results: List[DataProto],
        task_configs: List[Dict],
        rollout_n: int,
        round_assignments: List[List[Tuple[int, int]]]
    ) -> DataProto:
        """
        Aggregate results from K rounds by concatenating them.

        Since round_assignments are created sequentially in calculate_k_round_params
        (all rollouts for task 0, then task 1, etc.), and each round processes its
        assigned slice in order, simple concatenation preserves the correct ordering.

        Args:
            all_round_results: List of DataProto from each round
            task_configs: Original task configurations
            rollout_n: Number of rollouts per task
            round_assignments: Pre-calculated round assignments (for logging only)

        Returns:
            Aggregated DataProto with results in correct order
        """
        logger.info(f"Aggregating {len(all_round_results)} rounds using DataProto.concat")
        return DataProto.concat(all_round_results)
