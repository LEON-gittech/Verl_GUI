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
Rollout config
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class RolloutConfig:
    name: str = "vllm"
    # Agent type for action parsing: "uitars" (default) or "opencua"
    # - uitars: Uses structured action format with box tokens (e.g., Action: click(start_box='<|box_start|>(x,y)<|box_end|>'))
    # - opencua: Uses direct PyAutoGUI code in markdown code blocks with qwen25 coordinates
    agent_type: str = "uitars"
    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    limit_images: int = 16
    # Maximum number of images to keep in conversation history (sliding window)
    # 0 means no truncation, keeps all images
    max_history_images: int = 1

    # Async Dual-Pipeline for Step-GRPO (Performance Optimization)
    # When enabled with use_stepwise_logprob=True:
    # - Main thread: Light tokenization (10ms) → vLLM → Env execution
    # - Background thread: Full tokenization (200ms) → Cache step records
    # Expected speedup: ~25% reduction in step time (850ms → 620ms per step)
    # Set to False to use original synchronous flow (for debugging/comparison)
    enable_async_step_records: bool = False

    dtype: str = "bf16"
    gpu_memory_utilization: float = 0.6
    ignore_eos: bool = False
    enforce_eager: bool = False
    enable_chunked_prefill: bool = False  # only for v0 engine
    tensor_parallel_size: int = 1
    max_num_batched_tokens: int = 128000
    max_num_seqs: int = 32
    disable_log_stats: bool = True
    # If False, FSDPVLLMShardingManager will keep the vLLM model resident on GPU
    # and skip the sleep/offload cycle between iterations.
    enable_vllm_offload: bool = True
    # Control padding behavior for generated responses
    # True: dynamically pad to max length within each batch (reduces token waste)
    # False: pad all responses to fixed max_response_length (original behavior)
    enable_dynamic_padding: bool = False
    val_override_config: Dict[str, Any] = field(default_factory=dict)

    # Plan Injection Retry Configuration
    enable_retry_with_plan: bool = False  # Enable retry with plan injection for completely failed tasks
    plan_dir_path: str = "OSWorld/plan"  # Directory containing plan files (relative to project root)

    # Enhanced vLLM Initialization (from verl)
    # Set to True to use verl's enhanced initialization with comprehensive validation and new features
    # Set to False (default) to use Verl-GUI's legacy simple initialization
    use_enhanced_vllm_init: bool = False

    # New fields for enhanced mode (only used when use_enhanced_vllm_init=True)
    max_model_len: Optional[int] = 8192  # Context length, defaults to prompt_length + response_length
    enable_prefix_caching: bool = True  # Enable KV cache prefix sharing
    load_format: str = "dummy"  # Weight loading format: dummy/safetensors/auto/pt
    layered_summon: bool = False  # Use layered parameter loading (memory optimization)
    cudagraph_capture_sizes: Optional[list] = None  # Batch sizes for CUDA graph capture, e.g., [1,2,4,8,16,32]
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)  # Additional engine kwargs (vllm.*)
    free_cache_engine: bool = True  # Enable sleep/wake cycle for memory management
    repetition_penalty: float = 1.0  # Repetition penalty for sampling
    seed: int = 0  # Random seed for reproducibility

    # Storage optimization: reconstruct pixel_values from obs_messages in trainer
    # When enabled: stores obs_messages (~0.8GB) instead of pixel_values (67GB)
    # Requires: processor initialization in dp_actor for reconstruction
    use_obs_messages_reconstruction: bool = True  # Default: False (backward compatible)

    """auto keys"""
    prompt_length: int = field(default=-1, init=False)
    response_length: int = field(default=-1, init=False)
    max_steps: int = field(default=15, init=False)  # Propagated from env.max_steps

    def to_dict(self):
        return asdict(self)
