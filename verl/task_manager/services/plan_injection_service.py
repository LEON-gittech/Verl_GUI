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

"""Service for handling plan injection and retry logic."""

import copy
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional, Any

import numpy as np
import torch

from verl.protocol import DataProto

logger = logging.getLogger(__name__)


class PlanInjectionService:
    """
    Service responsible for plan injection and retry logic.

    This service handles:
    - Loading expert plans from disk
    - Detecting failed tasks
    - Building retry configurations with plan injection
    - Replacing failed rollouts with successful retries
    """

    def __init__(self, config, k_round_processor):
        """
        Initialize PlanInjectionService.

        Args:
            config: PPO configuration with plan_dir_path
            k_round_processor: K-round batch processor for retry execution
        """
        self.config = config
        self.k_round_processor = k_round_processor
        self.injection_handler = None  # Lazy initialization

    def _has_plan(self, task_config: Dict) -> bool:
        """Check if task has an expert plan available."""
        task_id = task_config.get('task_id')
        if not task_id:
            return False

        # Check if plan file exists
        plan_dir = self.config.worker.rollout.plan_dir_path
        plan_path = os.path.join(plan_dir, f"{task_id}.txt")
        return os.path.exists(plan_path)

    def _load_plan(self, task_config: Dict) -> str:
        """Load expert plan for task."""
        task_id = task_config['task_id']
        plan_dir = self.config.worker.rollout.plan_dir_path
        plan_path = os.path.join(plan_dir, f"{task_id}.txt")

        with open(plan_path, 'r') as f:
            plan = f.read().strip()

        return plan

    def detect_failed_tasks(
        self,
        eval_results: List[float],
        expanded_task_configs: List[Dict],
        rollout_n: int
    ) -> Dict[int, Dict]:
        """
        Group rollouts by task and detect which tasks have all rollouts failed.

        Args:
            eval_results: Evaluation results for each rollout
            expanded_task_configs: Expanded task configurations (task × rollout_n)
            rollout_n: Number of rollouts per task

        Returns:
            Dictionary mapping task indices to task info for failed tasks
        """
        # Group results by task
        task_results = defaultdict(lambda: {'task_id': None, 'task_config': None, 'results': []})

        for i, (result, config) in enumerate(zip(eval_results, expanded_task_configs)):
            task_idx = i // rollout_n

            task_id = config.get('id', f'task_{task_idx}')

            if task_results[task_idx]['task_id'] is None:
                task_results[task_idx]['task_id'] = task_id
                task_results[task_idx]['task_config'] = config

            task_results[task_idx]['results'].append(result)

        # Find tasks where all rollouts failed
        failed_tasks = {}
        for task_idx, data in task_results.items():
            # Check if all rollouts failed (eval_result == 0.0)
            if all(r == 0.0 for r in data['results']):
                failed_tasks[task_idx] = {
                    'task_id': data['task_id'],
                    'task_config': data['task_config'],
                    'num_rollouts': len(data['results'])
                }

        return failed_tasks

    def _check_plan_availability_batch(
        self,
        failed_tasks: Dict[int, Dict]
    ) -> List[Dict]:
        """
        Check plan availability for multiple failed tasks.

        Args:
            failed_tasks: Dict mapping task_idx to task info

        Returns:
            List of dicts with task info + plan_text for tasks with available plans
        """
        # Initialize injection handler if needed
        if not hasattr(self, 'injection_handler') or self.injection_handler is None:
            from OSWorld.mm_agents.injection_handler import PromptInjectionHandler
            plan_dir = getattr(self.config.worker.rollout, 'plan_dir_path', 'OSWorld/plan')
            self.injection_handler = PromptInjectionHandler(
                injection_method="plan",
                plan_dir_path=plan_dir
            )
            logger.info(f"Initialized injection handler with plan_dir: {plan_dir}")

        tasks_with_plans = []

        for task_idx, task_info in failed_tasks.items():
            task_id = task_info['task_id']
            task_config = task_info['task_config']

            # Extract app_name from task_config (try multiple fields)
            app_name = (task_config.get('domain') or
                       task_config.get('app') or
                       task_config.get('application'))

            # Load plan using injection_handler
            plan_text = self.injection_handler._load_plan_for_task(task_id, app_name)

            if plan_text:
                # Log plan details
                plan_preview = plan_text[:200] + "..." if len(plan_text) > 200 else plan_text
                num_steps = len([line for line in plan_text.split('\n') if line.strip() and line[0].isdigit()])

                logger.info(
                    f"✓ Plan found for task {task_id} (app: {app_name})\n"
                    f"  Plan has {num_steps} steps\n"
                    f"  Preview: {plan_preview}"
                )

                tasks_with_plans.append({
                    'task_idx': task_idx,
                    'task_id': task_id,
                    'task_config': task_config,
                    'plan_text': plan_text
                })
            else:
                logger.info(f"✗ No plan found for task {task_id} (app: {app_name}), skipping retry")

        return tasks_with_plans

    def _build_retry_task_configs(
        self,
        tasks_with_plans: List[Dict]
    ) -> List[Dict]:
        """
        Build task configs with plan injection for retry execution.

        Args:
            tasks_with_plans: List of task info dicts with plan_text

        Returns:
            List of modified task configs ready for K-round processing
        """
        retry_configs = []

        for task_info in tasks_with_plans:
            task_config = task_info['task_config']
            plan_text = task_info['plan_text']

            # Deep copy to avoid modifying original
            retry_config = copy.deepcopy(task_config)

            # Inject plan into instruction
            original_instruction = retry_config['instruction']
            injected_instruction = f"{original_instruction}\n\n{plan_text}"
            retry_config['instruction'] = injected_instruction

            # Add retry metadata for tracking
            retry_config['_retry_metadata'] = {
                'is_retry': True,
                'original_task_idx': task_info['task_idx'],
                'original_task_id': task_info['task_id'],
                'injection_method': 'plan',
                'plan_injected': True
            }

            retry_configs.append(retry_config)

            # Log injected instruction details
            original_len = len(original_instruction)
            injected_len = len(injected_instruction)
            plan_len = len(plan_text)

            logger.info(
                f"Built retry config for task {task_info['task_id']}:\n"
                f"  Original instruction: {original_len} chars\n"
                f"  Plan text: {plan_len} chars\n"
                f"  Injected instruction: {injected_len} chars ({injected_len - original_len} chars added)"
            )

        return retry_configs

    def _replace_stepwise_sample(
        self,
        target_batch: DataProto,
        source_batch: DataProto,
        target_idx: int,
        source_idx: int
    ):
        """Replace entire trajectory in stepwise mode.

        Stepwise structure in non_tensor_batch:
        - Outer: np.array([batch_size], dtype=object)
        - Each element: List[Tensor] for n_steps (variable length per step)

        Example:
            batch.non_tensor_batch['input_ids'][i] = [
                tensor([500]),   # Step 0: 500 tokens
                tensor([800]),   # Step 1: 800 tokens
                ...,
                tensor([1500])   # Step 14: 1500 tokens
            ]

        Args:
            target_batch: Batch to modify
            source_batch: Retry batch (batch_size = number of failed tasks)
            target_idx: Index in target batch to replace
            source_idx: Index in source batch to extract from
        """
        # Step 1: Replace nested list fields (entire trajectory = List[Tensor])
        # These fields contain: np.array([batch_size], dtype=object)
        # where each element is List[Tensor] of length n_steps
        nested_fields = [
            'input_ids', 'attention_mask', 'labels', 'position_ids',
            'responses', 'response_mask', 'multi_modal_inputs'
        ]

        for field in nested_fields:
            if field in target_batch.non_tensor_batch and field in source_batch.non_tensor_batch:
                # Extract entire trajectory (List[Tensor] or List[Dict] for multi_modal)
                # source_batch.non_tensor_batch[field] is np.array with shape (num_retry_tasks,)
                # source_batch.non_tensor_batch[field][source_idx] is List[Tensor] of length n_steps
                source_trajectory = source_batch.non_tensor_batch[field][source_idx]

                # Replace entire trajectory at target_idx
                # No deep copy needed - tensors are already on CPU, just replace reference
                target_batch.non_tensor_batch[field][target_idx] = source_trajectory

                if logger.isEnabledFor(logging.DEBUG):
                    num_steps = len(source_trajectory) if isinstance(source_trajectory, (list, np.ndarray)) else 0
                    logger.debug(
                        f"Replaced stepwise field '{field}' at trajectory {target_idx}: "
                        f"num_steps={num_steps}"
                    )

        # Step 2: Replace flat metadata fields
        # These are simple arrays/lists at batch level
        metadata_fields = ['uid', 'task_id']

        for field in metadata_fields:
            if field in target_batch.non_tensor_batch and field in source_batch.non_tensor_batch:
                target_batch.non_tensor_batch[field][target_idx] = source_batch.non_tensor_batch[field][source_idx]

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"Replaced metadata field '{field}' at index {target_idx}: "
                        f"value={source_batch.non_tensor_batch[field][source_idx]}"
                    )

    def _replace_nonstepwise_sample(
        self,
        target_batch: DataProto,
        source_batch: DataProto,
        target_idx: int,
        source_idx: int
    ):
        """Replace sample in non-stepwise mode (2D tensors in batch).

        Non-stepwise structure:
        - Sequence data in batch (TensorDict) as 2D tensors [batch_size, seq_len]
        - Metadata in non_tensor_batch as flat arrays/lists

        Example:
            batch.batch['input_ids'][i] = tensor([seq_len])  # Single padded sequence
            batch.non_tensor_batch['uid'][i] = "uid_001"     # Single string

        Args:
            target_batch: Batch to modify
            source_batch: Retry batch (batch_size = number of failed tasks)
            target_idx: Index in target batch to replace
            source_idx: Index in source batch to extract from
        """
        # Step 1: Replace tensor fields in batch (2D or 3D tensors)
        # These are standard tensors with shape [batch_size, ...seq_dims...]
        tensor_fields = [
            'input_ids',           # [batch_size, seq_len]
            'attention_mask',      # [batch_size, seq_len]
            'labels',              # [batch_size, seq_len]
            'position_ids',        # [batch_size, seq_len] or [batch_size, 3, seq_len] for MRoPE
            'responses',           # [batch_size, seq_len]
            'response_mask',       # [batch_size, seq_len]
            'token_level_scores'   # [batch_size, seq_len]
        ]

        for field in tensor_fields:
            if field in target_batch.batch and field in source_batch.batch:
                # Clone to avoid reference issues
                target_batch.batch[field][target_idx] = source_batch.batch[field][source_idx].clone()

                if logger.isEnabledFor(logging.DEBUG):
                    source_shape = source_batch.batch[field][source_idx].shape
                    logger.debug(
                        f"Replaced non-stepwise tensor field '{field}' at index {target_idx}: "
                        f"shape={source_shape}"
                    )

        # Step 2: Replace non-tensor metadata fields
        # These can be np.ndarray or List (after K-round aggregation)
        # Direct assignment works for both types
        metadata_fields = [
            'multi_modal_inputs',  # List[dict] or np.array of dicts
            'uid',                 # List[str] or np.array of strings
            'task_id'              # List[str] or np.array of strings
        ]

        for field in metadata_fields:
            if field in target_batch.non_tensor_batch and field in source_batch.non_tensor_batch:
                target_batch.non_tensor_batch[field][target_idx] = source_batch.non_tensor_batch[field][source_idx]

                if logger.isEnabledFor(logging.DEBUG):
                    value = source_batch.non_tensor_batch[field][source_idx]
                    value_type = type(value).__name__
                    logger.debug(
                        f"Replaced non-tensor field '{field}' at index {target_idx}: "
                        f"type={value_type}"
                    )

    def _replace_failed_rollouts_with_retries(
        self,
        original_batch: DataProto,
        retry_batch: DataProto,
        tasks_with_plans: List[Dict],
        rollout_n: int
    ) -> DataProto:
        """
        Replace failed rollouts with successful retry results.

        Strategy: For each successful retry, replace the LAST rollout slot
        of the corresponding failed task.

        Args:
            original_batch: Initial batch from K-round processing
            retry_batch: Retry batch (size = len(tasks_with_plans))
            tasks_with_plans: Metadata mapping retry_idx to original task_idx
            rollout_n: Number of rollouts per task in original batch

        Returns:
            Modified batch with replacements applied
        """
        # Deep copy to avoid modifying original
        modified_batch = copy.deepcopy(original_batch)

        retry_eval_results = retry_batch.batch['eval_results'].tolist()
        use_stepwise = original_batch.meta_info.get('use_stepwise_logprob', False)

        replacement_count = 0

        for retry_idx, task_info in enumerate(tasks_with_plans):
            retry_result = retry_eval_results[retry_idx]
            task_idx = task_info['task_idx']
            task_id = task_info['task_id']
            target_rollout_idx = (task_idx + 1) * rollout_n - 1

            # Log retry result
            if retry_result <= 0.0:
                logger.info(
                    f"✗ Retry FAILED for task {task_id}\n"
                    f"  Task index: {task_idx}\n"
                    f"  Retry eval_result: {retry_result:.2f}\n"
                    f"  Action: Keeping original {rollout_n} failed rollouts (indices {task_idx * rollout_n}-{target_rollout_idx})"
                )
                continue

            # Retry succeeded - log detailed replacement info
            logger.info(
                f"✓ Retry SUCCEEDED for task {task_id}\n"
                f"  Task index: {task_idx}\n"
                f"  Retry eval_result: {retry_result:.2f}\n"
                f"  Replacing rollout at index: {target_rollout_idx} (last rollout of task)\n"
                f"  Original rollout indices for this task: {task_idx * rollout_n}-{target_rollout_idx}"
            )

            # Replace data based on mode
            if use_stepwise:
                # Stepwise mode: nested lists in non_tensor_batch
                self._replace_stepwise_sample(
                    modified_batch, retry_batch, target_rollout_idx, retry_idx
                )
            else:
                # Non-stepwise mode: tensors in batch
                self._replace_nonstepwise_sample(
                    modified_batch, retry_batch, target_rollout_idx, retry_idx
                )

            # Update eval_results and rewards (common for both modes)
            modified_batch.batch['eval_results'][target_rollout_idx] = retry_batch.batch['eval_results'][retry_idx]
            modified_batch.batch['format_rewards'][target_rollout_idx] = retry_batch.batch['format_rewards'][retry_idx]
            modified_batch.batch['rewards'][target_rollout_idx] = retry_batch.batch['rewards'][retry_idx]

            # Add retry metadata
            if 'retry_metadata' not in modified_batch.non_tensor_batch:
                modified_batch.non_tensor_batch['retry_metadata'] = np.full(
                    len(modified_batch), None, dtype=object
                )

            modified_batch.non_tensor_batch['retry_metadata'][target_rollout_idx] = {
                'was_replaced': True,
                'original_task_idx': task_idx,
                'retry_eval_result': float(retry_result),
                'injection_method': 'plan'
            }

            replacement_count += 1

        # Log final summary
        failed_retry_count = len(tasks_with_plans) - replacement_count
        logger.info("="*60)
        logger.info("Retry Replacement Summary:")
        logger.info(f"  Total tasks with plans: {len(tasks_with_plans)}")
        logger.info(f"  Successful retries (replaced): {replacement_count}")
        logger.info(f"  Failed retries (kept original): {failed_retry_count}")
        if replacement_count > 0:
            replaced_task_ids = [
                task_info['task_id']
                for idx, task_info in enumerate(tasks_with_plans)
                if retry_eval_results[idx] > 0.0
            ]
            logger.info(f"  Replaced task IDs: {replaced_task_ids}")
        logger.info("="*60)

        return modified_batch

    def apply_retry_with_plan(
        self,
        initial_batch: DataProto,
        task_configs: List[Dict],
        rollout_n: int,
        rollout_service,
        performance_logger: Optional[Any] = None,
        mode: str = 'training'
    ) -> DataProto:
        """
        Apply retry with plan injection for completely failed tasks.

        This method:
        1. Detects tasks where ALL rollouts failed
        2. Checks plan availability for each failed task
        3. Executes retry rollouts using K-round processor (rollout_n=1)
        4. Replaces failed rollouts with successful retries

        Args:
            initial_batch: Batch from initial K-round processing
            task_configs: Original task configs (size N)
            rollout_n: Number of rollouts per task
            rollout_service: RolloutService instance for retry execution
            performance_logger: Optional performance logger
            mode: Execution mode

        Returns:
            Modified batch with retry replacements (or original if no retries)
        """
        logger.info("="*60)
        logger.info("Starting retry with plan injection phase")
        logger.info("="*60)

        # Extract eval_results from initial batch
        eval_results = initial_batch.batch['eval_results'].tolist()

        # Expand task_configs to match batch size (for detection logic)
        expanded_task_configs = [
            task for task in task_configs
            for _ in range(rollout_n)
        ]

        # Phase 1: Detect completely failed tasks
        failed_tasks = self.detect_failed_tasks(
            eval_results,
            expanded_task_configs,
            rollout_n
        )

        if not failed_tasks:
            logger.info("No completely failed tasks found, skipping retry phase")
            return initial_batch

        # Log detailed information about failed tasks
        failed_task_ids = [info['task_id'] for info in failed_tasks.values()]
        logger.info("="*60)
        logger.info(f"Detected {len(failed_tasks)} completely failed tasks:")
        for task_idx, task_info in failed_tasks.items():
            logger.info(
                f"  - Task {task_info['task_id']} (index {task_idx}): "
                f"{task_info['num_rollouts']} rollouts all failed"
            )
        logger.info("="*60)

        # Phase 2: Check plan availability
        logger.info("Checking plan availability for failed tasks...")
        tasks_with_plans = self._check_plan_availability_batch(failed_tasks)

        if not tasks_with_plans:
            logger.warning(
                f"No plans available for any of the {len(failed_tasks)} failed tasks, skipping retry phase\n"
                f"Failed task IDs: {failed_task_ids}"
            )
            return initial_batch

        # Log which tasks will be retried
        tasks_with_plan_ids = [info['task_id'] for info in tasks_with_plans]
        tasks_without_plan_ids = [tid for tid in failed_task_ids if tid not in tasks_with_plan_ids]

        logger.info("="*60)
        logger.info("Plan Availability Results:")
        logger.info(f"  Tasks with plans (will retry): {len(tasks_with_plans)}")
        for task_info in tasks_with_plans:
            logger.info(f"    ✓ {task_info['task_id']}")
        if tasks_without_plan_ids:
            logger.info(f"  Tasks without plans (skipped): {len(tasks_without_plan_ids)}")
            for task_id in tasks_without_plan_ids:
                logger.info(f"    ✗ {task_id}")
        logger.info("="*60)

        # Phase 3: Build retry task configs
        retry_task_configs = self._build_retry_task_configs(tasks_with_plans)

        logger.info(f"Built {len(retry_task_configs)} retry task configs with plan injection")

        # Phase 4: Execute retry using K-round processor (rollout_n=1)
        logger.info("Executing retry rollouts through K-round processor...")

        retry_batch = self.k_round_processor.process_in_k_rounds(
            task_configs=retry_task_configs,
            rollout_service=rollout_service,
            rollout_n=1,  # ONE retry per failed task
            sync_shapes=True,
            performance_logger=performance_logger,
            mode=mode
        )

        # Log retry execution results
        retry_eval_results = retry_batch.batch['eval_results'].tolist()
        logger.info("="*60)
        logger.info(f"Retry execution complete, batch size: {len(retry_batch)}")
        logger.info("Retry Evaluation Results:")
        for idx, task_info in enumerate(tasks_with_plans):
            result = retry_eval_results[idx]
            status = "✓ SUCCESS" if result > 0.0 else "✗ FAILED"
            logger.info(
                f"  {status} - Task {task_info['task_id']}: eval_result={result:.2f}"
            )
        logger.info("="*60)

        # Phase 5: Replace failed rollouts with successful retries
        modified_batch = self._replace_failed_rollouts_with_retries(
            original_batch=initial_batch,
            retry_batch=retry_batch,
            tasks_with_plans=tasks_with_plans,
            rollout_n=rollout_n
        )

        # Log final impact summary
        original_eval_results = initial_batch.batch['eval_results'].tolist()
        modified_eval_results = modified_batch.batch['eval_results'].tolist()

        original_success_count = sum(1 for r in original_eval_results if r > 0.0)
        modified_success_count = sum(1 for r in modified_eval_results if r > 0.0)
        improvement = modified_success_count - original_success_count

        logger.info("="*60)
        logger.info("Retry with Plan Injection - FINAL SUMMARY")
        logger.info("="*60)
        logger.info(f"Total batch size: {len(modified_batch)}")
        logger.info(f"Original successful rollouts: {original_success_count}/{len(original_eval_results)}")
        logger.info(f"After retry successful rollouts: {modified_success_count}/{len(modified_eval_results)}")
        logger.info(f"Improvement: +{improvement} successful rollouts")
        logger.info(f"Success rate change: {original_success_count/len(original_eval_results):.1%} → {modified_success_count/len(modified_eval_results):.1%}")
        logger.info("="*60)

        return modified_batch
