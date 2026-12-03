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

"""Component bundle for initialized rollout cluster components."""

from dataclasses import dataclass
from typing import Optional, Dict, Any, List

from verl.single_controller.base.worker_group import WorkerGroup
from verl.task_manager.checkpoint_manager import CheckpointManager
from verl.task_manager.services.env_worker_pool import EnvWorkerPool


@dataclass
class ComponentBundle:
    """
    Bundle containing all initialized rollout cluster components.
    
    This structure holds the results of parallel initialization, providing
    a clean interface for passing fully-initialized components to the
    RolloutOrchestrator.
    """
    
    # Core components
    rollout_worker_group: WorkerGroup
    env_worker_pool: Optional[EnvWorkerPool]
    checkpoint_manager: CheckpointManager
    
    # Data processing components
    data_components: Dict[str, Any]  # tokenizer, processor, val_dataloader, logger
    
    # Initialization metadata
    initialization_time_seconds: float
    
    # Optional components
    original_worker_group: Optional[WorkerGroup] = None  # Ray PR #45699 fix - keep original reference
    checkpoint_step: Optional[int] = None
    
    # Resource allocation metadata
    num_vllm_workers: int = 0
    num_env_workers: int = 0
    
    # Timing breakdown for analysis
    vllm_creation_time: float = 0.0
    env_creation_time: float = 0.0
    checkpoint_download_time: float = 0.0
    data_components_time: float = 0.0
    
    # Distributed downloaders (for passing to checkpoint manager)
    distributed_downloaders: Optional[List] = None
    
    def __post_init__(self):
        """Populate metadata after initialization."""
        if self.rollout_worker_group:
            self.num_vllm_workers = len(self.rollout_worker_group._workers)
        
        if self.env_worker_pool:
            self.num_env_workers = len(self.env_worker_pool.workers)
    
    def get_timing_summary(self) -> Dict[str, float]:
        """
        Get detailed timing breakdown for performance analysis.
        
        Returns:
            Dictionary with timing information
        """
        return {
            "total_time": self.initialization_time_seconds,
            "vllm_creation": self.vllm_creation_time,
            "env_creation": self.env_creation_time, 
            "checkpoint_download": self.checkpoint_download_time,
            "data_components": self.data_components_time,
            "parallel_efficiency": self._calculate_parallel_efficiency()
        }
    
    def _calculate_parallel_efficiency(self) -> float:
        """
        Calculate parallel initialization efficiency.
        
        Returns:
            Efficiency ratio (0.0 to 1.0, where 1.0 = perfect parallelism)
        """
        sequential_time = (
            self.vllm_creation_time + 
            self.env_creation_time + 
            self.checkpoint_download_time + 
            self.data_components_time
        )
        
        if sequential_time == 0:
            return 1.0
            
        return min(1.0, sequential_time / self.initialization_time_seconds)
    
    def validate_components(self) -> bool:
        """
        Validate that all critical components are properly initialized.

        Returns:
            True if all components are valid, False otherwise
        """
        if not self.rollout_worker_group or not self.rollout_worker_group._workers:
            return False

        if self.env_worker_pool is not None:
            if not self.env_worker_pool.workers:
                return False

        if not self.checkpoint_manager:
            return False

        if not self.data_components or not self.data_components.get('tokenizer'):
            return False

        return True