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
PPO config
"""

import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Optional, Tuple

from ..workers.config import WorkerConfig
from .performance_config import PerformanceMonitoringConfig


def recursive_post_init(dataclass_obj):
    if hasattr(dataclass_obj, "post_init"):
        dataclass_obj.post_init()

    for attr in fields(dataclass_obj):
        if is_dataclass(getattr(dataclass_obj, attr.name)):
            recursive_post_init(getattr(dataclass_obj, attr.name))


@dataclass
class AzureStorageConfig:
    """Azure Blob Storage configuration."""
    storage_account: str = ""
    container: str = "checkpoints"
    sas_token: str = ""
    temp_dir: str = "/tmp/azure_checkpoints"
    use_small_files_archive: bool = False  # Enable zip archive for small files (< 1GB) during upload

    def post_init(self):
        # Azure configuration should be provided through config only
        pass


@dataclass
class FilesystemStorageConfig:
    """Filesystem Storage configuration."""
    path: str = "./shared_storage"  # Root path for local / shared filesystem storage
    
    def post_init(self):
        # Ensure path exists or can be created
        pass


@dataclass
class StorageConfig:
    """Unified storage configuration."""
    backend: str = "filesystem"  # "azure" or "filesystem"
    
    # Backend-specific configurations
    azure: AzureStorageConfig = field(default_factory=AzureStorageConfig)
    filesystem: FilesystemStorageConfig = field(default_factory=FilesystemStorageConfig)

    # Experiment isolation
    experiment_prefix: str = ""  # e.g., "exp_001" or "ppo_qwen_2025"

    # Common settings (these will be under experiment_prefix)
    checkpoint_prefix: str = "checkpoint"
    batch_prefix: str = "batch"
    validation_prefix: str = "validation"
    max_checkpoints_to_keep: int = 3

    # Serialization format (Azure backend only)
    # SafeTensors provides 9-12x faster serialization for large tensors
    # compared to torch.save() by using zero-copy and memory mapping
    # Default: False (backward compatible, uses torch.save)
    use_safetensors: bool = False

    def post_init(self):
        # Validate backend selection
        if self.backend not in ["azure", "filesystem"]:
            raise ValueError(f"Invalid storage backend: {self.backend}. Must be 'azure' or 'filesystem'")

    def get_checkpoint_path(self, suffix: str = "") -> str:
        """Get full checkpoint path with experiment prefix."""
        # Always use experiment prefix
        parts = []
        if self.experiment_prefix:
            parts.append(self.experiment_prefix)
        parts.append(self.checkpoint_prefix)
        if suffix:
            parts.append(suffix)
        return "/".join(parts)

    def get_batch_path(self, suffix: str = "") -> str:
        """Get full batch path with experiment prefix."""
        # Always use experiment prefix
        parts = []
        if self.experiment_prefix:
            parts.append(self.experiment_prefix)
        parts.append(self.batch_prefix)
        if suffix:
            parts.append(suffix)
        return "/".join(parts)

    def get_validation_path(self, suffix: str = "") -> str:
        """Get full validation path with experiment prefix."""
        # Always use experiment prefix
        parts = []
        if self.experiment_prefix:
            parts.append(self.experiment_prefix)
        parts.append(self.validation_prefix)
        if suffix:
            parts.append(suffix)
        return "/".join(parts)


@dataclass
class DataConfig:
    train_files: str = ""
    val_files: str = ""
    prompt_key: str = "prompt"
    answer_key: str = "answer"
    image_key: str = "images"
    max_prompt_length: int = 512
    max_response_length: int = 512
    rollout_batch_size: int = 512
    val_batch_size: int = -1
    format_prompt: Optional[str] = None
    shuffle: bool = True
    seed: int = 1
    max_pixels: int = 4194304
    min_pixels: int = 262144
    # Expert dataset configuration (used for SFT loss, trace replacement, and SFT-only mode)
    expert_dataset_path: Optional[str] = None  # Path to expert dataset directory (domain/*.pt structure)
    expert_batch_size: int = 8                 # Number of expert samples per batch (for SFT training)
    shuffle_expert: bool = True                # Shuffle expert data at trace/sample level
    expert_epochs: int = 3                     # Number of epochs through expert dataset
    pad_token_id: int = 151643                 # Padding token ID (Qwen2-VL default)
    expert_parallel_workers: int = 8           # Number of threads for parallel data loading
    examples_dir: str = "examples"             # Auto-set in post_init based on env.use_new_desktop_env
    expert_task_ids_file: str = "data/task_splits/self_rolled_new_task.txt"  # File containing expert task IDs for metrics tracking


@dataclass
class AlgorithmConfig:
    gamma: float = 1.0
    lam: float = 1.0
    step_grpo_weight: float = 1.0
    adv_estimator: str = "step_grpo"
    disable_kl: bool = False
    use_kl_loss: bool = False
    kl_penalty: str = "kl"
    kl_coef: float = 1e-3
    kl_type: str = "fixed"
    kl_horizon: int = 10000  # Fixed: was float=0.0, should be int with reasonable default
    kl_target: float = 0.1   # Fixed: was 0.0, now set to reasonable default for adaptive mode
    # KL loss type for GRPO (when use_kl_loss=True)
    # Options: "kl"(k1), "abs", "mse"(k2), "low_var_kl"(k3), "full"
    # Append "+" for gradient trick: "k1+", "low_var_kl+" (recommended)
    kl_loss_type: str = "low_var_kl+"
    kl_loss_coef: float = 1e-3

    # Backward-compatible alias for enable_separate_cluster (default None)
    async_mode: Optional[bool] = None

    # Cluster architecture configuration
    enable_separate_cluster: bool = True  # Enable separate trainer and rollout clusters
    enable_async_queue: bool = False       # Enable async task queue (requires enable_separate_cluster=True)
    async_queue_size: int = 2              # Size of async task queue (concurrent requests)

    padding_strategy: str = "random"  # Strategy for padding incomplete batches: "repeat" or "random"
    # SFT loss configuration for combined SFT + RL training
    enable_sft_loss: bool = False  # Enable SFT loss for supervised fine-tuning baseline
    sft_loss_coef: float = 1.0     # Weight for SFT loss (alpha in α·L_sft + β·L_rl)
    ppo_loss_coef: float = 1.0     # Weight for PPO/RL loss (beta, default 1.0)
    # Trace replacement configuration for step-GRPO
    enable_trace_replacement: bool = False  # Replace failed traces with expert traces
    # LUFFY configuration for mixed-policy GRPO
    luffy_mode: bool = False  # Enable LUFFY: always mix 1 off-policy + (N-1) on-policy per task
    luffy_gamma: float = 0.1  # Policy shaping parameter: f(x) = x/(x+γ) for off-policy samples
    luffy_only_all_fail: bool = True  # Only replace traces for groups where ALL traces failed (like traditional mode)
    # SFT-only mode configuration
    sft_only_mode: bool = False    # Enable SFT-only training (bypasses all rollout interaction)
    # Dynamic expert hash map configuration
    enable_dynamic_hashmap: bool = False  # Enable dynamic expert trace updates from successful rollouts
    dynamic_hashmap_update_freq: int = 1  # Update frequency (update every N batches, default: 1 = every batch)
    # Update strategy: "random" selects randomly among successful traces,
    # "shortest_step" selects trace with fewest steps,
    # "highest_oldlogprob" selects trace with highest mean old_log_prob,
    # "lowest_entropy" selects trace with lowest mean entropy.
    # valid_strategies = ["random", "shortest_step", "highest_oldlogprob", "lowest_entropy"]
    dynamic_hashmap_update_strategy: str = "random"
    # Filter out traces where last two steps are repetitive (model stuck in loop)
    dynamic_hashmap_filter_repetition: bool = True
    # Similarity threshold for repetition detection (0-1, using ROUGE-L like metric)
    dynamic_hashmap_repetition_sim_threshold: float = 0.8  # Filter if similarity > 0.8

    # Batch accumulation configuration (sync mode + reconstruction only)
    enable_batch_accumulation: bool = False  # Accumulate batches until enough valid groups
    batch_accumulation_threshold: float = 1.0  # Fraction of global_batch_size for valid group threshold (1.0 = valid groups must equal batch size)

    # Solved task filtering (curriculum learning)
    # Tasks where ALL rollouts succeeded will be filtered from future batches
    filter_solved_tasks: bool = True  # Enable filtering of solved tasks from dataloader
    solved_task_threshold: float = 0.9  # Minimum eval_result for a rollout to be considered "success"

    # Standalone evaluation mode
    eval_only: bool = False  # Run evaluation only (no training loop), then exit

    def __post_init__(self):
        """Post-initialization for backward compatibility and validation."""
        # Auto-migration: async_mode → enable_separate_cluster
        if self.async_mode is not None:
            self.enable_separate_cluster = self.async_mode

        # Validation: async queue requires separate clusters
        if self.enable_async_queue and not self.enable_separate_cluster:
            raise ValueError(
                "enable_async_queue=True requires enable_separate_cluster=True. "
                "Async queue only works with separate trainer and rollout clusters."
            )

        # Log final configuration
        if self.enable_separate_cluster:
            mode = "async queue" if self.enable_async_queue else "synchronous"
            logging.info(f"Cluster mode: SEPARATE with {mode} task exchange")
        else:
            logging.info("Cluster mode: COLOCATED (traditional single-cluster)")


@dataclass
class TrainerConfig:
    total_episodes: int = 10
    max_steps: Optional[int] = None
    project_name: str = "easy_r1"
    logger: Tuple[str] = ("console", "wandb")
    wandb_run_id: Optional[str] = None  # Resume existing run by ID
    nnodes: int = 1
    n_gpus_per_node: int = 8
    critic_warmup: int = 0
    val_freq: int = -1
    val_before_train: bool = True
    val_only: bool = False
    val_generations_to_log: int = 3  # Log 3 validation generations (changed from 0)
    save_freq: int = 5  # Save checkpoint every 5 episodes (changed from -1/disabled)
    save_limit: int = 3  # Keep last 3 checkpoints (changed from -1/unlimited)
    save_checkpoint_path: Optional[str] = None
    load_checkpoint_path: Optional[str] = None

    # Trajectory logging configuration
    log_rollout_trajectories: bool = True  # Enable rollout trajectory table logging to wandb

    # Probability histogram logging configuration (LUFFY analysis)
    prob_histogram_enabled: bool = False   # Enable token prob distribution histogram logging
    prob_histogram_freq: int = 1          # Log histograms every N training steps

    def post_init(self):
        # save_checkpoint_path will be set in PPOConfig.post_init() using storage.experiment_prefix
        pass

@dataclass
class EnvConfig:
    num_envs: int = 0  # 0 = auto-compute from n_gpus_per_node * nnodes * micro_batch_size
    max_steps: int = 15
    screen_size: Tuple[int, int] = (1920, 1080)
    use_new_desktop_env: bool = True  # Use new desktop_env API (recording via controller, enable_proxy, etc.)
    disable_proxy: bool = True  # Disable proxy for OSWorld tasks (True = no proxy, False = use proxy)
    enable_recording: bool = False  # Enable screen recording during rollout (saves recording.mp4)

@dataclass
class TaskManagerConfig:
    poll_interval_seconds: int = 5
    debug: bool = False  # Debug mode: preserve request/response files for debugging
    overfit: bool = False  # Overfit mode: resubmit initial batch instead of iterating dataset

    # GPU Memory Management Configuration
    gpu_memory_threshold: float = 10.0  # GPU utilization threshold (percent)
    gpu_poll_interval: float = 5.0      # Seconds between GPU memory checks
    gpu_management_timeout: float = 300.0  # Max time to wait for GPU availability (seconds)

@dataclass
class ValidationConfig:
    """Configuration for validation processing"""
    enable_k_round_processing: bool = True
    max_concurrent_tasks: Optional[int] = None
    log_round_details: bool = True

@dataclass
class InitializationConfig:
    """Configuration for parallel initialization in rollout cluster"""
    parallel_enabled: bool = False  # Enable parallel initialization
    timeout_seconds: int = 300      # Timeout for parallel operations (5 min for large models)
    vllm_verification_enabled: bool = True  # Verify vLLM actors after creation


@dataclass
class CheckpointConfig:
    """Configuration for FSDP checkpoint recovery and management"""
    fsdp_recovery_dir: str = "./checkpoints/fsdp_recovery"     # Node-local FSDP recovery checkpoint directory
    fsdp_max_keep: int = 3                                     # Keep latest N FSDP checkpoints locally
    save_optimizer_in_fsdp: bool = True                        # Include optimizer in FSDP checkpoints for recovery
    upload_fsdp_to_azure: bool = False                         # Upload FSDP sharded checkpoints to Azure (for multi-node recovery)
    clean_local: bool = False                                  # Clean all local FSDP checkpoints on training nodes before starting
    # Azure FSDP checkpoint cleanup configuration
    enable_azure_fsdp_cleanup: bool = False                    # Enable automatic cleanup of old Azure FSDP checkpoints (default: disabled)
    azure_fsdp_max_to_keep: int = 3                            # Number of Azure FSDP checkpoints to keep when cleanup is enabled


@dataclass
class EvalConfig:
    """Configuration for standalone evaluation mode."""
    output_dir: str = ""  # Directory to save evaluation results (defaults to trainer.save_checkpoint_path if empty)


@dataclass
class PPOConfig:
    data: DataConfig = field(default_factory=DataConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    task_manager: TaskManagerConfig = field(default_factory=TaskManagerConfig)
    performance_monitoring: PerformanceMonitoringConfig = field(default_factory=PerformanceMonitoringConfig)
    azure_storage: AzureStorageConfig = field(default_factory=AzureStorageConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)  # Unified storage config
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    initialization: InitializationConfig = field(default_factory=InitializationConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)  # Local checkpoint config
    eval: EvalConfig = field(default_factory=EvalConfig)  # Standalone evaluation config

    def post_init(self):
        self.worker.rollout.prompt_length = self.data.max_prompt_length
        self.worker.rollout.response_length = self.data.max_response_length
        self.worker.rollout.max_steps = self.env.max_steps
        self.worker.actor.disable_kl = self.algorithm.disable_kl
        self.worker.actor.use_kl_loss = self.algorithm.use_kl_loss
        self.worker.actor.kl_penalty = self.algorithm.kl_penalty
        self.worker.actor.kl_coef = self.algorithm.kl_coef
        # Propagate KL loss type configuration (for GRPO with gradient trick)
        self.worker.actor.kl_loss_type = self.algorithm.kl_loss_type
        self.worker.actor.kl_loss_coef = self.algorithm.kl_loss_coef
        # Propagate SFT loss configuration to actor
        self.worker.actor.enable_sft_loss = self.algorithm.enable_sft_loss
        self.worker.actor.sft_loss_coef = self.algorithm.sft_loss_coef
        self.worker.actor.ppo_loss_coef = self.algorithm.ppo_loss_coef
        # Propagate obs_messages reconstruction flag from rollout to actor
        self.worker.actor.use_obs_messages_reconstruction = self.worker.rollout.use_obs_messages_reconstruction
        # Propagate LUFFY configuration to actor
        self.worker.actor.luffy_mode = self.algorithm.luffy_mode
        self.worker.actor.luffy_gamma = self.algorithm.luffy_gamma

        # Automatically set examples_dir based on use_new_desktop_env
        if self.env.use_new_desktop_env:
            self.data.examples_dir = "examples"
        else:
            self.data.examples_dir = "examples_org"

        # Always auto-compute num_envs from GPU config (ignore any value from launch scripts)
        computed = (
            self.trainer.n_gpus_per_node
            * self.trainer.nnodes
            * self.worker.actor.micro_batch_size_per_device_for_experience
        )
        if self.env.num_envs != computed:
            logging.info(
                f"Overriding env.num_envs={self.env.num_envs} → {computed} "
                f"({self.trainer.n_gpus_per_node} GPUs × {self.trainer.nnodes} nodes "
                f"× {self.worker.actor.micro_batch_size_per_device_for_experience} micro_batch)"
            )
        self.env.num_envs = computed

        # Set save_checkpoint_path using storage.experiment_prefix instead of trainer.experiment_name
        if self.trainer.save_checkpoint_path is None:
            self.trainer.save_checkpoint_path = os.path.join(
                "checkpoints",
                self.trainer.project_name,
                self.storage.experiment_prefix
            )


    def deep_post_init(self):
        recursive_post_init(self)

    def to_dict(self):
        return asdict(self)
