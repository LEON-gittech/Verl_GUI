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
Lightweight validation adapter that delegates rollout execution to RolloutService
while handling validation-specific concerns like metric logging and result saving.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch

logger = logging.getLogger(__name__)


class ValidationAdapter:
    """
    Thin adapter layer for validation that uses RolloutService for execution.
    
    This adapter handles validation-specific concerns:
    - Loading validation tasks from dataloader
    - Calling RolloutService with validation mode
    - Logging metrics to wandb/swanlab
    - Saving evaluation results to JSON
    
    The actual rollout execution is delegated to RolloutService, avoiding
    code duplication and maintaining a single source of truth for rollout logic.
    """
    
    def __init__(
        self,
        config,
        rollout_service,
        storage,
        val_dataloader=None,
        logger_tracker=None,
        performance_logger=None
    ):
        """
        Initialize ValidationAdapter.
        
        Args:
            config: PPO configuration
            rollout_service: RolloutService instance for execution
            storage: Storage backend for signals
            val_dataloader: Validation dataloader
            logger_tracker: Logger for metrics (wandb/swanlab)
            performance_logger: Optional performance logger
        """
        self.config = config
        self.rollout_service = rollout_service
        self.storage = storage
        self.val_dataloader = val_dataloader
        self.logger_tracker = logger_tracker
        self.performance_logger = performance_logger
        
        logger.info("ValidationAdapter initialized")
    
    def check_for_signals(self) -> List[int]:
        """
        Check for validation signals from training cluster.
        
        Returns:
            List of global steps that need validation
        """
        if not self.val_dataloader or not self.logger_tracker:
            return []
        
        signal_files = self.storage.list(self.config.storage.get_validation_path(), "validate_step_*.signal")
        signals = []
        
        for signal_file in signal_files:
            # Extract step from filename
            filename = Path(signal_file).name
            if filename.startswith("validate_step_") and filename.endswith(".signal"):
                try:
                    step = int(filename[14:-7])  # Remove prefix and suffix
                    signals.append(step)
                except ValueError:
                    continue
        
        return sorted(signals)
    
    def execute_validation(self, global_step: int, standalone: bool = False):
        """
        Execute validation for a specific global step.

        This method:
        1. Loads validation tasks from dataloader
        2. Calls RolloutService with mode='validation'
        3. Processes results and logs metrics
        4. Saves evaluation results to JSON

        Args:
            global_step: Current training step
            standalone: If True, skip signal file operations (for eval_only mode)
        """
        mode_str = "STANDALONE" if standalone else "SIGNAL-TRIGGERED"
        logger.info(f"Executing validation for global_step {global_step} (mode: {mode_str})")
        validation_start_time = time.time()

        # Collect all validation tasks
        all_task_configs = []
        for batch_dict in self.val_dataloader:
            all_task_configs.extend(batch_dict)

        total_tasks = len(all_task_configs)
        logger.info(f"Starting validation with {total_tasks} tasks")

        if not all_task_configs:
            logger.warning("No validation tasks found")
            return

        # Execute validation using RolloutService with validation mode
        batch_results = self.rollout_service.execute_full_rollout(
            task_configs=all_task_configs,
            performance_logger=self.performance_logger,
            mode='validation'  # Key difference: validation mode
        )

        # Process validation results
        self._process_validation_results(
            batch_results,
            all_task_configs,
            global_step,
            validation_start_time
        )

        # Signal file operations (skip in standalone mode)
        if not standalone:
            # Mark validation as completed
            self.storage.save("", self.config.storage.get_validation_path(f"completed_step_{global_step}.done"), "text")

            # Remove the processed signal
            self.storage.delete(self.config.storage.get_validation_path(f"validate_step_{global_step}.signal"))

        logger.info(f"Validation completed for global_step {global_step}")
    
    def _process_validation_results(
        self,
        batch_results,
        task_configs,
        global_step: int,
        start_time: float
    ):
        """
        Process validation results and log metrics.
        
        Args:
            batch_results: DataProto containing validation results
            task_configs: Original task configurations
            global_step: Current training step
            start_time: Validation start time
        """
        # Extract evaluation results and rewards
        eval_results = batch_results.batch.get("eval_results", torch.zeros(len(task_configs)))
        rewards = batch_results.batch.get("rewards", eval_results)
        
        # Save evaluation results to JSON
        save_path = Path(self.config.trainer.save_checkpoint_path) / f"eval_results_at_{global_step}.json"
        save_dict = {}
        
        for i, task_config in enumerate(task_configs):
            task_id = task_config.get("task_id", task_config.get("id", f"task_{i}"))
            save_dict[task_id] = float(eval_results[i])
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(save_dict, f, indent=4)
        
        # Calculate metrics
        validation_time = time.time() - start_time
        all_rewards = rewards if isinstance(rewards, torch.Tensor) else torch.tensor(rewards)
        
        if all_rewards.dim() > 1:
            all_rewards = all_rewards.sum(-1)  # Sum over sequence dimension if present
        
        reward_score = all_rewards.mean().item()
        reward_std = all_rewards.std().item()
        
        # Calculate OSWorld success metrics (score > 0.5)
        osworld_success_threshold = 0.5
        successful_tasks = all_rewards > osworld_success_threshold
        success_count = successful_tasks.sum().item()
        success_rate = successful_tasks.float().mean().item()
        
        # Prepare metrics for logging
        val_metrics = {
            "val/reward_score": reward_score,
            "val/reward_std": reward_std,
            "val/num_samples": len(all_rewards),
            "val/validation_time": validation_time,
            "val/osworld_success_count": success_count,
            "val/osworld_success_rate": success_rate,
            "val/osworld_success_percentage": success_rate * 100,
        }
        
        # Log metrics to tracker
        if self.logger_tracker:
            self.logger_tracker.log(data=val_metrics, step=global_step)
        
        # Log summary
        max_score = all_rewards.max().item()
        min_score = all_rewards.min().item()
        
        logger.info(f"=== VALIDATION SUMMARY for step {global_step} ===")
        logger.info(f"Total samples: {len(all_rewards)}")
        logger.info(f"Score range: [{min_score:.4f}, {max_score:.4f}], Mean: {reward_score:.4f}, Std: {reward_std:.4f}")
        logger.info(f"OSWorld Success (>0.5): {success_count}/{len(all_rewards)} tasks ({success_rate:.1%})")
        logger.info(f"Validation time: {validation_time:.3f}s")
        logger.info(f"Results saved to: {save_path}")
        logger.info("=== END VALIDATION SUMMARY ===")