import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set
from collections import defaultdict
import shutil
import numpy as np

import torch
import torch.distributed as dist

from .ray_trainer import RayPPOTrainer, apply_kl_penalty, compute_advantage, _timer, reduce_metrics
from .metrics import compute_data_metrics, compute_timing_metrics, compute_throughout_metrics
from .expert_hashmap import (
    ExpertStep, SFTStep,
    ExpertHashMap, SFTHashMap,
)
from .processing.stepwise_flatten import prepare_stepwise_flat_batch
from .services.trace_replacement_service import TraceReplacementService
from ..utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.communication.storage import Storage
from verl.protocol import DataProto

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [AsyncTrainer] - %(levelname)s - %(message)s")


class AsyncRayPPOTrainer(RayPPOTrainer):
    """
    The asynchronous version of RayPPOTrainer.
    In the v4 architecture, this class is a pure training worker. It does not
    handle any file system polling or signaling. It receives training jobs
    from the TrainerTaskManager via Ray RPC.

    =========================================================================
    WandB Metrics 说明 / WandB Metrics Documentation
    =========================================================================

    1. Tracked Expert Tasks Metrics (跟踪的专家任务指标)
    ----------------------------------------
    专家任务 = 从 data.expert_task_ids_file 加载的任务ID集合
    Tracked expert tasks = Task IDs loaded from data.expert_task_ids_file

    - tracked_expert_tasks/count_with_onpolicy_data:
        当前batch中有on-policy轨迹的专家任务数
        Number of expert tasks with on-policy traces in current batch

    - tracked_expert_tasks/count_with_success:
        至少有一个on-policy轨迹成功(eval_result>=0.9)的专家任务数
        Number of expert tasks with ≥1 successful on-policy trace

    - tracked_expert_tasks/success_rate:
        成功任务占比 = count_with_success / count_with_onpolicy_data
        Success rate = count_with_success / count_with_onpolicy_data

    - expert_hashmap_updates/trace_details_table:
        WandB表格，记录更新到expert hashmap的轨迹详情
        WandB table with traces that updated expert hashmap
        (包含is_expert列区分on-policy/off-policy)

    2. Curriculum Learning Metrics (课程学习指标)
    ----------------------------------------
    严格定义: 一个任务的**所有rollouts**都>=0.9才算fully mastered
    Strict definition: ALL rollouts of a task must be >= 0.9 to be fully mastered

    - curriculum/num_fully_mastered_tasks:
        当前batch中所有rollouts都>=0.9的任务数
        Number of tasks where ALL rollouts >= 0.9 in current batch

    - curriculum/fully_mastered_task_ids:
        完全掌握任务的ID列表(逗号分隔)
        Comma-separated list of fully mastered task IDs

    3. Expert Hashmap Update Metrics (专家缓存更新指标)
    ----------------------------------------
    - expert_hashmap_updates/total_updated:
        本轮更新的任务数(新增+替换)
        Number of tasks updated this round (new + replaced)

    - expert_hashmap_updates/newly_added:
        新加入hashmap的任务数
        Number of newly added tasks

    - expert_hashmap_updates/replaced:
        被更好轨迹替换的任务数
        Number of tasks replaced with better traces

    - expert_hashmap_updates/successful_candidates:
        本轮有成功轨迹的任务数
        Number of tasks with successful traces this round

    - expert_hashmap_updates/selection_strategy:
        选择策略(0=shortest_step, 1=highest_oldlogprob, 2=lowest_entropy, 3=random)
        Selection strategy (0=shortest_step, 1=highest_oldlogprob, 2=lowest_entropy, 3=random)

    =========================================================================
    """

    def __init__(self, *args, **kwargs):
        # Check if SFT-only mode is enabled
        if len(args) > 0 and hasattr(args[0], 'algorithm') and hasattr(args[0].algorithm, 'sft_only_mode'):
            sft_only_mode = getattr(args[0].algorithm, 'sft_only_mode', False)
        elif 'config' in kwargs and hasattr(kwargs['config'], 'algorithm') and hasattr(kwargs['config'].algorithm, 'sft_only_mode'):
            sft_only_mode = getattr(kwargs['config'].algorithm, 'sft_only_mode', False)
        else:
            sft_only_mode = False

        super().__init__(*args, **kwargs)

        # For SFT-only mode, disable reference policy and critic
        if sft_only_mode:
            logging.info("SFT-only mode detected: disabling reference policy and critic initialization")
            self.use_reference_policy = False
            self.use_critic = False

        # Initialize worker groups (ActorRollout/Critic/RefPolicy) as in parent class
        self.init_workers()
        self.epoch_counter = 0
        
        # Initialize global_step counter (essential for async training)
        self.global_step = 0

        # Initialize storage factory only for normal RL mode (not SFT-only)
        if not sft_only_mode:
            backend_config = {}
            if self.config.storage.backend == "azure":
                backend_config = self.config.storage.azure.__dict__ if hasattr(self.config.storage.azure, '__dict__') else self.config.storage.azure
            elif self.config.storage.backend == "filesystem":
                backend_config = {"path": self.config.storage.filesystem.path}

            self.storage = Storage(self.config.storage.backend, backend_config)

            # Storage operations are now handled by Storage factory
            if self.config.storage.backend == "azure":
                logging.info("Azure Storage checkpoint management enabled via Storage factory")
            else:
                logging.info("Using local filesystem for checkpoint management")
        else:
            # SFT-only mode: No storage needed (no checkpoints, no rollout coordination)
            self.storage = None
            logging.info("SFT-only mode: skipping storage backend initialization")

        # Log KL penalty and reference policy configuration (skip in SFT-only mode)
        if not sft_only_mode:
            logging.info(f"KL penalty disabled: {self.config.algorithm.disable_kl}")
            logging.info(f"KL coefficient: {self.config.algorithm.kl_coef}")
            if hasattr(self, "use_reference_policy"):
                logging.info(f"Reference policy enabled: {self.use_reference_policy}")

        # Initialize logger for metrics tracking (wandb, tensorboard, etc.)
        from verl.utils.logger import Tracker
        self.logger = Tracker(loggers=self.config.trainer.logger, config=self.config.to_dict())
        logging.info(f"Initialized metrics logger with backends: {self.config.trainer.logger}")

        # Initialize expert trace hashmap
        self.expert_hashmap: Optional[ExpertHashMap] = None

        enable_sft = getattr(self.config.algorithm, 'enable_sft_loss', False)
        enable_trace_replacement = getattr(self.config.algorithm, 'enable_trace_replacement', False)

        if not sft_only_mode:
            expert_dataset_path = getattr(self.config.data, 'expert_dataset_path', None)

            # Load expert traces for SFT/trace replacement
            if (enable_sft or enable_trace_replacement) and expert_dataset_path:
                expert_modes = []
                if enable_sft:
                    expert_modes.append("SFT loss")
                if enable_trace_replacement:
                    expert_modes.append("trace replacement")
                logging.info(f"Loading expert traces for {' + '.join(expert_modes)} from: {expert_dataset_path}")
                self.expert_hashmap = ExpertHashMap(expert_dataset_path)

                # STRICT VALIDATION: Ensure expert traces are loaded when trace replacement is enabled
                enable_luffy = getattr(self.config.algorithm, 'luffy_mode', False)
                if (enable_trace_replacement or enable_luffy) and len(self.expert_hashmap) == 0:
                    raise ValueError(
                        f"Trace replacement/LUFFY mode enabled but no expert traces loaded!\n"
                        f"  Path configured: {expert_dataset_path}\n"
                        f"  Traces loaded: {len(self.expert_hashmap)}\n"
                        f"\n"
                        f"Possible causes:\n"
                        f"  1. Path does not exist or is inaccessible\n"
                        f"  2. Directory is empty or has incorrect structure (expected: domain/{{task_id}}_{{step}}.pt)\n"
                        f"  3. .pt files are corrupted or have wrong format\n"
                        f"\n"
                        f"Solutions:\n"
                        f"  - Check path exists: ls -la {expert_dataset_path}\n"
                        f"  - Use absolute path instead of relative path\n"
                        f"  - Verify directory structure: find {expert_dataset_path} -name '*.pt' | head\n"
                        f"  - OR disable trace replacement: algorithm.enable_trace_replacement=False algorithm.luffy_mode=False"
                    )

            # Warn if features enabled but no paths configured
            if (enable_sft or enable_trace_replacement) and not expert_dataset_path:
                logging.warning("SFT/trace replacement enabled but expert_dataset_path not configured")
        else:
            logging.info("SFT-only mode: skipping hashmap initialization")

        # Initialize processor for centralized obs_messages reconstruction (NEW FLOW)
        # Must be initialized before TraceReplacementService to provide tokenizer
        self.processor = None
        from verl.utils.tokenizer import get_processor
        model_path = self.config.worker.actor.model.model_path
        self.processor = get_processor(
            model_path,
            trust_remote_code=True,
        )
        logging.info(f"Initialized processor: {model_path}")

        # Initialize trace replacement service with tokenizer for response decoding
        self.trace_replacement_service = TraceReplacementService(
            expert_hashmap=self.expert_hashmap,
            config=self.config,
            tokenizer=self.processor.tokenizer if self.processor else None
        )
        if self.expert_hashmap is not None:
            enable_luffy = getattr(self.config.algorithm, 'luffy_mode', False)
            luffy_only_all_fail = getattr(self.config.algorithm, 'luffy_only_all_fail', False)
            if enable_luffy:
                mode_desc = f"LUFFY mode (only_all_fail={luffy_only_all_fail})"
            else:
                mode_desc = "trace replacement"
            logging.info(f"✓ Initialized TraceReplacementService with {len(self.expert_hashmap)} expert traces for {mode_desc}")

        # Dynamic hashmap persistence configuration
        self.dynamic_hashmap_enabled = getattr(self.config.algorithm, 'enable_dynamic_hashmap', False)
        self.dynamic_hashmap_state_path: Optional[Path] = None

        if self.dynamic_hashmap_enabled and self.expert_hashmap is not None:
            # Derive persistence path from experiment_prefix
            experiment_prefix = getattr(self.config.storage, 'experiment_prefix', None) or "default_experiment"
            self.dynamic_hashmap_cache_dir = Path("./dynamic_hashmap_cache") / experiment_prefix
            self.dynamic_hashmap_state_path = self.dynamic_hashmap_cache_dir / "hashmap_state.pt"

            logging.debug(f"[DynamicHashMap] Persistence path: {self.dynamic_hashmap_state_path}")

            # Try to recover from persisted state (takes priority over dataset)
            if self.dynamic_hashmap_state_path.exists():
                logging.debug(f"[DynamicHashMap] Found persisted state, attempting recovery...")

                # Get pre-recovery counts
                pre_recovery_count = len(self.expert_hashmap)

                if self.expert_hashmap.load_state(str(self.dynamic_hashmap_state_path)):
                    post_recovery_count = len(self.expert_hashmap)
                    size_info = self.expert_hashmap.get_state_size_info()

                    logging.info(
                        f"[DynamicHashMap] Recovery successful: "
                        f"{pre_recovery_count} (dataset) -> {post_recovery_count} (recovered), "
                        f"{size_info['total_steps']} total steps, "
                        f"{size_info['num_updates']} historical updates"
                    )
                else:
                    logging.warning(
                        f"[DynamicHashMap] Recovery failed, using dataset traces only "
                        f"({pre_recovery_count} traces)"
                    )
            else:
                logging.debug(f"[DynamicHashMap] No persisted state found, using dataset traces")

        logging.info("AsyncRayPPOTrainer Worker Initialized (data loading handled by TaskManager).")
        # print(f"World size: {self.actor_rollout_wg.world_size}")

        # Load expert task IDs for metrics tracking
        expert_task_ids_file = getattr(self.config.data, 'expert_task_ids_file', "self_rolled_new_task.txt")
        self.expert_task_ids = self._load_expert_task_ids(expert_task_ids_file)

    def is_ready(self) -> bool:
        """A simple method for the TaskManager to check connectivity."""
        return True

    def _load_expert_task_ids(self, filepath: str) -> Set[str]:
        """Load expert task IDs from file for tracking success metrics.

        Args:
            filepath: Path to file containing expert task IDs.
                      Configurable via data.expert_task_ids_file (default: "self_rolled_new_task.txt")
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Expert task IDs file not found: {filepath} (CWD: {os.getcwd()})")

        expert_ids = set()
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Support both formats:
                # 1. Plain UUID per line
                # 2. "N→UUID" format with arrow
                if '→' in line:
                    parts = line.split('→')
                    if len(parts) == 2:
                        expert_ids.add(parts[1].strip())
                else:
                    # Plain UUID format
                    expert_ids.add(line)

        if not expert_ids:
            raise ValueError(f"Expert task IDs file is empty or has invalid format: {filepath}")

        print(f"[ExpertTaskIDs] Loaded {len(expert_ids)} expert task IDs from {filepath}")
        logging.info(f"Loaded {len(expert_ids)} expert task IDs for metrics tracking from {filepath}")
        return expert_ids

    def _construct_sft_dataproto(
        self,
        failed_tasks: List[str]
    ) -> Optional[DataProto]:
        """
        Construct a separate DataProto for SFT expert steps.

        Args:
            failed_tasks: List of task_ids for tasks that failed

        Returns:
            DataProto containing ONLY expert steps from failed tasks, or None if no steps
        """
        if not failed_tasks or self.expert_hashmap is None:
            return None

        all_expert_steps = []

        # Collect all expert steps for failed tasks
        for task_id in failed_tasks:
            expert_steps = self.expert_hashmap.get_expert_steps(task_id)
            all_expert_steps.extend(expert_steps)

        if not all_expert_steps:
            return None

        # Determine max length for padding
        max_len = max(step["input_ids"].size(-1) for step in all_expert_steps)
        pad_token_id = getattr(self.config.data, 'pad_token_id', 151643)  # Qwen2-VL default

        # Pad all steps to max_len (left padding)
        device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")

        padded_input_ids = []
        padded_attention_mask = []
        padded_position_ids = []
        padded_labels = []
        padded_loss_mask = []  # Renamed from response_mask (aligned with latest verl)
        multi_modal_list = []

        for step in all_expert_steps:
            step_len = step["input_ids"].size(-1)
            pad_len = max_len - step_len

            if pad_len > 0:
                # Left-pad input_ids
                input_ids = torch.cat([
                    torch.full((pad_len,), pad_token_id, dtype=step["input_ids"].dtype, device=device),
                    step["input_ids"].to(device)
                ])
                # Left-pad attention_mask
                attention_mask = torch.cat([
                    torch.zeros(pad_len, dtype=step["attention_mask"].dtype, device=device),
                    step["attention_mask"].to(device)
                ])
                # Left-pad position_ids (3D: [3, seq_len])
                position_ids = torch.cat([
                    torch.ones((3, pad_len), dtype=step["position_ids"].dtype, device=device),
                    step["position_ids"].to(device)
                ], dim=1)
                # Left-pad labels with -100
                labels = torch.cat([
                    torch.full((pad_len,), -100, dtype=step["labels"].dtype, device=device),
                    step["labels"].to(device)
                ])
                # Left-pad loss_mask with 0
                loss_mask = torch.cat([
                    torch.zeros(pad_len, dtype=torch.float32, device=device),
                    step["loss_mask"].to(device)
                ])
            else:
                input_ids = step["input_ids"].to(device)
                attention_mask = step["attention_mask"].to(device)
                position_ids = step["position_ids"].to(device)
                labels = step["labels"].to(device)
                loss_mask = step["loss_mask"].to(device)

            padded_input_ids.append(input_ids)
            padded_attention_mask.append(attention_mask)
            padded_position_ids.append(position_ids)
            padded_labels.append(labels)
            padded_loss_mask.append(loss_mask)  # Collect padded loss_mask

            # Collect multi-modal inputs
            mm_dict = {}
            if step.get("pixel_values") is not None:
                mm_dict["pixel_values"] = step["pixel_values"].to(device)
            if step.get("image_grid_thw") is not None:
                mm_dict["image_grid_thw"] = step["image_grid_thw"].to(device)
            multi_modal_list.append(mm_dict)

        # Stack into batched tensors
        batch_dict = {
            "input_ids": torch.stack(padded_input_ids),
            "attention_mask": torch.stack(padded_attention_mask),
            "position_ids": torch.stack(padded_position_ids),
            "labels": torch.stack(padded_labels),
            "loss_mask": torch.stack(padded_loss_mask),  # Include loss_mask (aligned with latest verl)
        }

        non_tensor_dict = {
            "multi_modal_inputs": np.array(multi_modal_list, dtype=object)
        }

        sft_proto = DataProto.from_dict(tensors=batch_dict, non_tensors=non_tensor_dict)
        sft_proto.meta_info["is_sft"] = True
        sft_proto.meta_info["pad_token_id"] = pad_token_id

        logging.info(f"Constructed SFT DataProto with {len(all_expert_steps)} expert steps from {len(failed_tasks)} failed tasks")

        return sft_proto

    # NOTE: get_next_task_batch() method REMOVED
    # Data loading is now handled by TrainerTaskManager on the entry node
    # This AsyncRayPPOTrainer only handles model training logic

    def _create_dataloader(self) -> None:
        """
        Override the base class _create_dataloader() method.
        In async mode, data loading is handled by TrainerTaskManager on the entry node.
        This AsyncRayPPOTrainer worker only handles model computation.
        """
        # For async mode, we don't need actual dataloaders on worker nodes
        # Set dummy values to satisfy parent class expectations
        self.train_dataset = None
        self.train_dataloader = None
        self.val_dataset = None
        self.val_dataloader = None
        self.training_steps = self.config.trainer.max_steps or 1000  # fallback value

        # Ensure config is properly set for training steps
        if hasattr(self.config.worker.actor.optim, "training_steps"):
            self.config.worker.actor.optim.training_steps = self.training_steps
        if hasattr(self.config.worker.critic.optim, "training_steps"):
            self.config.worker.critic.optim.training_steps = self.training_steps

        logging.info("AsyncRayPPOTrainer: Skipped dataloader creation (handled by TaskManager)")
        logging.info(f"Training steps set to: {self.training_steps}")

    # -------------------------
    #  Stepwise → Flat step batch
    # -------------------------
    def _compute_trace_token_level_scores(self, rewards_1d: torch.Tensor, response_mask_2d: torch.Tensor) -> torch.Tensor:
        """Broadcast per-trace scalar rewards to token level and apply response mask.

        Args:
            rewards_1d: [B] tensor of per-trace rewards on the correct device
            response_mask_2d: [B, L] float tensor, 1 for valid tokens and 0 for padding

        Returns:
            [B, L] token-level scores tensor
        """
        assert rewards_1d.dim() == 1 and response_mask_2d.dim() == 2
        B, L = response_mask_2d.shape
        assert rewards_1d.shape[0] == B
        return rewards_1d.unsqueeze(1).expand(-1, L) * response_mask_2d

    def _balance_batch(self, batch: DataProto, metrics: Dict[str, Any], logging_prefix: str = "row_seqlen") -> None:
        """Balance by token count.

        - step_grpo (flat rows): balance by each row's sequence length from attention_mask.
        - otherwise: defer to parent implementation.
        """
        is_step_grpo = batch.meta_info.get("adv_estimator") == "step_grpo"
        if not is_step_grpo:
            return super()._balance_batch(batch, metrics, logging_prefix)

        world_size = self.actor_rollout_wg.world_size if hasattr(self, "actor_rollout_wg") else 1
        if world_size <= 1:
            return
        row_lengths = batch.batch["attention_mask"].sum(dim=-1).to(dtype=torch.int64).tolist()
        partitions = get_seqlen_balanced_partitions(row_lengths, k_partitions=world_size, equal_size=True)
        reorder_idx_list = [j for part in partitions for j in part]
        reorder_idx = torch.tensor(reorder_idx_list)

        # Reorder according to partitions
        batch.reorder(reorder_idx)
        stats = log_seqlen_unbalance(seqlen_list=row_lengths, partitions=partitions, prefix=logging_prefix)
        metrics.update(stats)

    # =========================================================================
    # Phase 2 Helper Functions: Shared preprocessing logic across training modes
    # =========================================================================

    def _get_world_size(self) -> int:
        """Get world size from actor worker group."""
        if hasattr(self.actor_rollout_wg, "world_size"):
            return self.actor_rollout_wg.world_size
        return len(self.actor_rollout_wg._workers)

    def _pad_batch_to_world_size(self, batch: DataProto) -> Tuple[DataProto, int]:
        """Pad DataProto to world_size divisor for uniform distribution.

        Args:
            batch: Input DataProto to pad

        Returns:
            Tuple of (padded_batch, pad_size)
        """
        from verl.protocol import pad_dataproto_to_divisor
        world_size = self._get_world_size()
        padding_strategy = getattr(self.config.algorithm, "padding_strategy", "repeat")
        return pad_dataproto_to_divisor(batch, world_size, padding_strategy=padding_strategy)

    def _preprocess_ppo_batch(self, batch: DataProto, use_reconstruction: bool = False) -> Tuple[DataProto, int]:
        """
        FULL preprocessing pipeline for PPO training data (trace-level input).
        Steps: trace_replacement → hashmap_update → flatten → pad → balance → old_log_probs

        This is the COMPLETE preprocessing for all PPO-based training modes.
        Includes trace-level operations (trace replacement, hashmap update) that must happen BEFORE flatten.

        Args:
            batch: Input batch (trace-level, will be flattened to step-level)
            use_reconstruction: If True, skip old_log_probs computation (done in worker)

        Returns:
            Tuple of (preprocessed_batch, pad_size)
        """
        # =====================================================================
        # TRACE-LEVEL OPERATIONS (before flatten)
        # =====================================================================

        # 1. Save original eval_results for metrics computation
        if hasattr(batch, 'batch') and batch.batch is not None and "eval_results" in batch.batch:
            batch.non_tensor_batch["original_eval_results"] = batch.batch["eval_results"].clone()

        # 2. Log reward statistics BEFORE trace replacement
        if hasattr(batch, 'batch') and batch.batch is not None and "rewards" in batch.batch:
            rewards = batch.batch["rewards"]
            logging.info(
                f"[PPO Preprocess] Reward statistics before trace replacement: "
                f"mean={rewards.mean():.4f}, std={rewards.std():.4f}, min={rewards.min():.4f}, max={rewards.max():.4f}"
            )

        # 3. Trace replacement (if enabled)
        if getattr(self.config.algorithm, 'enable_trace_replacement', False) and self.expert_hashmap is not None:
            num_replaced, num_failed = self.trace_replacement_service.replace_failed_traces_with_experts(batch)
            if num_replaced > 0:
                rewards_after = batch.batch["rewards"]
                logging.info(
                    f"[PPO Preprocess] Trace replacement: {num_replaced} replaced, "
                    f"rewards after: mean={rewards_after.mean():.4f}, std={rewards_after.std():.4f}, "
                    f"min={rewards_after.min():.4f}, max={rewards_after.max():.4f}"
                )

        # NOTE: Filtering of invalid groups is now done in train_manager.py via split_by_valid_groups()
        # This ensures the batch passed to train() has exactly global_batch_size valid groups

        # NOTE: Hashmap update moved to AFTER training in _train_step_grpo/_update_dynamic_hashmap
        # This allows using old_log_probs for the "highest_oldlogprob" strategy

        # =====================================================================
        # STEP-LEVEL OPERATIONS (after flatten)
        # NOTE: Use 'flat' variable to avoid confusion with trace-level 'batch'
        # =====================================================================

        # 5. Flatten trace-level to step-level
        flat = prepare_stepwise_flat_batch(batch, self.config)
        logging.info(f"[PPO Preprocess] Flattened to {len(flat)} step-level samples")

        # 5.1 Ensure each step's response ends with EOS token (151645)
        # If not, append EOS token at the last response position
        EOS_TOKEN_ID = 151645
        if flat.batch is not None:
            responses = flat.batch.get("responses")
            response_mask = flat.batch.get("response_mask")
            if responses is not None and response_mask is not None:
                batch_size = responses.shape[0]
                fixed_count = 0
                for i in range(batch_size):
                    # Find last position where response_mask is 1
                    mask_i = response_mask[i]
                    response_positions = (mask_i > 0).nonzero(as_tuple=True)[0]
                    if len(response_positions) > 0:
                        last_pos = response_positions[-1].item()
                        last_token = responses[i, last_pos].item()
                        if last_token != EOS_TOKEN_ID:
                            # Fix: Set the last response token to EOS
                            responses[i, last_pos] = EOS_TOKEN_ID
                            fixed_count += 1
                            if fixed_count <= 3:
                                logging.warning(
                                    f"[EOS Fix] Sample {i}: replaced token {last_token} with EOS at pos={last_pos}"
                                )
                if fixed_count > 0:
                    logging.info(f"[PPO Preprocess] Fixed {fixed_count}/{batch_size} samples missing EOS token")
                else:
                    logging.info(f"[PPO Preprocess] EOS token check passed for {batch_size} samples")

        # 6. Pad to world_size
        flat, pad_size = self._pad_batch_to_world_size(flat)
        logging.info(f"[PPO Preprocess] Padded batch to {len(flat)} samples (pad_size={pad_size})")

        # 7. Balance batch
        self._balance_batch(flat, metrics={})
        logging.info("[PPO Preprocess] Balanced batch")

        # 8. Compute old_log_probs (unless worker reconstruction mode)
        if not use_reconstruction:
            old_lp_proto = self.actor_rollout_wg.compute_log_probs(flat)
            flat = flat.union(old_lp_proto)
            logging.info("[PPO Preprocess] Computed old_log_probs")

        return flat, pad_size

    def _prepare_sft_batch(self, sft_batch: DataProto) -> Tuple[DataProto, int]:
        """
        Prepare SFT batch for training.
        Steps: pad to world_size

        Args:
            sft_batch: SFT training data (already step-level)

        Returns:
            Tuple of (padded_sft_batch, pad_size)
        """
        sft_batch, pad_size = self._pad_batch_to_world_size(sft_batch)
        logging.info(f"[SFT Preprocess] Padded SFT batch to {len(sft_batch)} samples (pad_size={pad_size})")
        return sft_batch, pad_size

    def _add_timing_to_metrics(self, timing_metrics: Dict[str, float], all_metrics: Dict[str, Any], mode_name: str) -> None:
        """Log timing summary and add timing/* metrics to all_metrics.

        Args:
            timing_metrics: Dict of timing name → time in seconds
            all_metrics: Dict to add timing metrics to
            mode_name: Name of training mode for logging
        """
        if timing_metrics:
            timing_summary = ", ".join([f"{name}: {time:.3f}s" for name, time in timing_metrics.items()])
            logging.info(f"[{mode_name}] Timing: {timing_summary}")
            for name, time_val in timing_metrics.items():
                all_metrics[f"timing/{name}"] = time_val

    def _extract_trajectory_data(
        self,
        batch: DataProto,
        flat: Optional[DataProto] = None,
        old_log_probs: Optional[torch.Tensor] = None,
        entropy: Optional[torch.Tensor] = None,
        trace_filter: Optional[Set[Tuple[str, int]]] = None
    ) -> List[Dict[str, Any]]:
        """Extract per-trajectory data for logging with per-step text.

        Args:
            batch: Original trace-level batch (nested structure)
            flat: Flattened step-level batch (optional)
            old_log_probs: Token-level log probabilities [num_steps, seq_len]
            entropy: Token-level entropy [num_steps, seq_len]
            trace_filter: Optional set of (task_id, trace_idx) tuples to extract.
                         If None, extract all traces. If provided, only extract matching traces.

        Returns:
            List of trajectory dicts for logging, each with per-step data
        """
        trajectories = []

        try:
            num_traj = len(batch)
            task_ids = batch.non_tensor_batch.get("task_id", [f"task_{i}" for i in range(num_traj)])
            rewards = batch.batch.get("rewards", torch.zeros(num_traj))
            eval_results = batch.batch.get("eval_results", torch.zeros(num_traj))

            # Get tokenizer for detokenization (skip special tokens)
            tokenizer = self.processor.tokenizer if self.processor else None

            # Get is_expert_trace if available
            is_expert_trace = batch.non_tensor_batch.get("is_expert_trace", None)
            if is_expert_trace is None and flat is not None:
                is_expert_step = flat.non_tensor_batch.get("is_expert_step", None)
                if is_expert_step is not None:
                    trace_index = flat.non_tensor_batch.get("trace_index", None)
                    if trace_index is not None:
                        is_expert_trace = np.zeros(num_traj, dtype=bool)
                        for step_idx, traj_idx in enumerate(trace_index):
                            if is_expert_step[step_idx]:
                                is_expert_trace[traj_idx] = True

            # Get nested input_ids and response_mask from original batch
            nested_input_ids = batch.non_tensor_batch.get("input_ids", None)  # List[List[Tensor]]
            nested_response_mask = batch.non_tensor_batch.get("response_mask", None)  # List[List[Tensor]]

            for trace_idx in range(num_traj):
                # Get task_id for this trace
                task_id = str(task_ids[trace_idx]) if hasattr(task_ids, '__getitem__') else str(task_ids)

                # Skip if filter provided and this trace not in filter
                if trace_filter is not None and (task_id, trace_idx) not in trace_filter:
                    continue

                traj_data = {
                    "task_id": task_id,
                    "trace_idx": trace_idx,
                    "reward": float(rewards[trace_idx].item()) if torch.is_tensor(rewards) else float(rewards),
                    "eval_result": float(eval_results[trace_idx].item()) if torch.is_tensor(eval_results) else float(eval_results),
                    "is_expert": bool(is_expert_trace[trace_idx]) if is_expert_trace is not None else False,
                    "steps": [],
                }

                # Extract per-step data
                if flat is not None and old_log_probs is not None:
                    trace_index = flat.non_tensor_batch.get("trace_index", None)
                    flat_response_mask = flat.batch.get("response_mask", None)
                    flat_input_ids = flat.batch.get("input_ids", None)

                    if trace_index is not None and flat_response_mask is not None:
                        # Find steps belonging to this trace
                        trace_mask = (trace_index == trace_idx)
                        step_indices = np.where(trace_mask)[0]

                        # Since flat batch is now in chronological order, use simple enumeration
                        for local_step_idx, global_step_idx in enumerate(step_indices):
                            step_data = {
                                "step_idx": local_step_idx,  # Simple enumeration (flat is chronologically ordered)
                                "logprob": 0.0,
                                "entropy": 0.0,
                                "input_text": "",
                                "response_text": "",
                            }

                            # Get logprob and entropy for this step
                            mask = flat_response_mask[global_step_idx].bool()
                            if mask.any():
                                step_data["logprob"] = float(old_log_probs[global_step_idx][mask].mean().item())
                                if entropy is not None:
                                    step_data["entropy"] = float(entropy[global_step_idx][mask].mean().item())

                            # Detokenize input and response (skip special tokens)
                            if tokenizer is not None and flat_input_ids is not None:
                                try:
                                    step_ids = flat_input_ids[global_step_idx]
                                    step_mask = flat_response_mask[global_step_idx]

                                    # Input tokens: where response_mask is 0
                                    input_mask = (step_mask == 0)
                                    input_ids = step_ids[input_mask].tolist()

                                    # Response tokens: where response_mask is 1
                                    response_ids = step_ids[step_mask.bool()].tolist()

                                    # Decode skipping special tokens (vision pad, etc.)
                                    step_data["input_text"] = tokenizer.decode(
                                        input_ids, skip_special_tokens=True
                                    )
                                    step_data["response_text"] = tokenizer.decode(
                                        response_ids, skip_special_tokens=True
                                    )
                                except Exception as e:
                                    logging.debug(f"Failed to detokenize step {global_step_idx}: {e}")

                            traj_data["steps"].append(step_data)

                trajectories.append(traj_data)

        except Exception as e:
            logging.warning(f"Failed to extract trajectory data: {e}")

        return trajectories

    def _extract_prob_histograms(
        self,
        batch: DataProto,
        flat: DataProto,
        old_log_probs: Optional[torch.Tensor] = None
    ) -> Dict[str, Dict]:
        """Extract per-task token probability histograms for LUFFY analysis.

        Groups data by task_id, separates on-policy vs off-policy traces,
        and extracts token-level probabilities for histogram logging.

        Args:
            batch: Original trace-level batch (nested structure)
            flat: Flattened step-level batch with trace_index, is_expert_step, etc.
            old_log_probs: Token-level log probabilities [num_steps, seq_len]

        Returns:
            Dict[task_id, Dict] where each task has:
                - "on_policy": {"trace_idx": int, "reward": float, "steps": [{"step_idx": int, "probs": List[float]}, ...]}
                - "off_policy": Optional, same structure (only if off-policy trace exists)
        """
        task_prob_data = {}

        try:
            if old_log_probs is None and "old_log_probs" in flat.batch:
                old_log_probs = flat.batch["old_log_probs"]

            if old_log_probs is None:
                logging.warning("[ProbHistogram] No old_log_probs available, skipping histogram extraction")
                return task_prob_data

            # Get metadata from flat batch (step-level)
            num_steps = len(flat)
            trace_index = flat.non_tensor_batch.get("trace_index", None)
            step_index = flat.non_tensor_batch.get("step_index", None)
            is_expert_step = flat.non_tensor_batch.get("is_expert_step", None)
            response_mask = flat.batch.get("response_mask", None)

            # Get task_ids from batch (trace-level), NOT from flat
            # task_id is not expanded to step-level in stepwise_flatten.py
            trace_task_ids = batch.non_tensor_batch.get("task_id", None)

            if trace_index is None:
                logging.warning("[ProbHistogram] Missing trace_index, skipping histogram extraction")
                return task_prob_data

            if trace_task_ids is None:
                logging.warning("[ProbHistogram] Missing task_id in batch, skipping histogram extraction")
                return task_prob_data

            # Get rewards from batch (trace-level)
            rewards = batch.batch.get("rewards", torch.zeros(len(batch)))

            # Convert trace_task_ids to list
            if hasattr(trace_task_ids, 'tolist'):
                trace_task_ids = trace_task_ids.tolist()
            elif not isinstance(trace_task_ids, list):
                trace_task_ids = list(trace_task_ids)

            # Convert trace_index to list for indexing
            if hasattr(trace_index, 'tolist'):
                trace_index = trace_index.tolist()
            if hasattr(step_index, 'tolist'):
                step_index = step_index.tolist() if step_index is not None else list(range(num_steps))
            if is_expert_step is not None and hasattr(is_expert_step, 'tolist'):
                is_expert_step = is_expert_step.tolist()

            # Convert log_probs to probs: prob = exp(log_prob)
            probs = torch.exp(old_log_probs)  # [num_steps, seq_len]

            # Build: task_id → trace_idx → {is_expert, steps[]}
            task_trace_map = {}  # task_id -> {trace_idx -> {"is_expert": bool, "steps": []}}

            for global_step_idx in range(num_steps):
                traj_idx = int(trace_index[global_step_idx])
                # Get task_id from trace-level via trace_index mapping
                task_id = str(trace_task_ids[traj_idx])
                local_step_idx = int(step_index[global_step_idx]) if step_index else global_step_idx
                is_expert = bool(is_expert_step[global_step_idx]) if is_expert_step is not None else False

                # Initialize task entry
                if task_id not in task_trace_map:
                    task_trace_map[task_id] = {}

                # Initialize trace entry
                if traj_idx not in task_trace_map[task_id]:
                    task_trace_map[task_id][traj_idx] = {
                        "is_expert": is_expert,
                        "reward": float(rewards[traj_idx].item()) if torch.is_tensor(rewards) else float(rewards[traj_idx]),
                        "steps": []
                    }

                # Extract valid token probs using response_mask
                step_probs = probs[global_step_idx]  # [seq_len]
                if response_mask is not None:
                    mask = response_mask[global_step_idx].bool()
                    valid_probs = step_probs[mask].cpu().tolist()
                else:
                    # Use all non-zero probs
                    valid_probs = step_probs[step_probs > 0].cpu().tolist()

                task_trace_map[task_id][traj_idx]["steps"].append({
                    "step_idx": local_step_idx,
                    "probs": valid_probs
                })

            # Convert to final format: one on-policy + one off-policy per task
            for task_id, traces in task_trace_map.items():
                task_prob_data[task_id] = {}

                # Find best on-policy trace (highest reward among on-policy traces)
                on_policy_traces = [(idx, t) for idx, t in traces.items() if not t["is_expert"]]
                off_policy_traces = [(idx, t) for idx, t in traces.items() if t["is_expert"]]

                if on_policy_traces:
                    # Select trace with highest reward
                    best_on = max(on_policy_traces, key=lambda x: x[1]["reward"])
                    # Sort steps by step_idx
                    best_on[1]["steps"].sort(key=lambda s: s["step_idx"])
                    task_prob_data[task_id]["on_policy"] = {
                        "trace_idx": best_on[0],
                        "reward": best_on[1]["reward"],
                        "steps": best_on[1]["steps"]
                    }

                if off_policy_traces:
                    # Select first off-policy trace (usually only one per task in LUFFY)
                    best_off = off_policy_traces[0]
                    best_off[1]["steps"].sort(key=lambda s: s["step_idx"])
                    task_prob_data[task_id]["off_policy"] = {
                        "trace_idx": best_off[0],
                        "reward": best_off[1]["reward"],
                        "steps": best_off[1]["steps"]
                    }

            logging.info(f"[ProbHistogram] Extracted histogram data for {len(task_prob_data)} tasks")

        except Exception as e:
            logging.warning(f"[ProbHistogram] Failed to extract histogram data: {e}")

        return task_prob_data

    def _finalize_training_step(self, all_metrics: Dict[str, Any], save_checkpoint: bool, mode_name: str) -> Optional[dict]:
        """Log metrics, increment epoch counter, optionally save checkpoint (phase1 only).

        Phase 1 saves FSDP locally, merges, and uploads MERGED checkpoint to Azure.
        Phase 2 (FSDP upload) is deferred and called by TrainerTaskManager after batch publishing.

        Args:
            all_metrics: Dict of metrics to log
            save_checkpoint: Whether to save checkpoint after training
            mode_name: Name of training mode for logging

        Returns:
            Checkpoint info dict if saved (for phase2), otherwise None.
            The dict includes 'azure_path' which is the checkpoint path for rollout detection.
        """
        self.logger.log(data=all_metrics, step=self.global_step)
        logging.info(f"[{mode_name}] Logged {len(all_metrics)} metrics for step {self.global_step}")

        self.epoch_counter += 1

        if save_checkpoint:
            # Only execute phase1 - phase2 is called by TrainerTaskManager after batch publishing
            return self._save_checkpoint_phase1()
        else:
            logging.info(f"[{mode_name}] Skipping checkpoint save")
            return None

    # =========================================================================
    # End of Phase 2 Helper Functions
    # =========================================================================

    def _update_dynamic_hashmap(
        self,
        batch: DataProto,
        flat: DataProto,
        all_metrics: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Update dynamic expert hashmap after training.

        This method is called AFTER training completes to allow using old_log_probs
        for the "highest_oldlogprob" strategy or entropy for "lowest_entropy" strategy.

        Args:
            batch: Original trace-level batch (before flatten)
            flat: Flattened step-level batch with trace_index mapping (after reorder)
            all_metrics: Metrics dict to add hashmap update stats

        Returns:
            update_stats dict if updates occurred, None otherwise
        """
        if not getattr(self.config.algorithm, 'enable_dynamic_hashmap', False):
            return None

        if self.trace_replacement_service is None:
            return None

        update_freq = getattr(self.config.algorithm, 'dynamic_hashmap_update_freq', 1)
        if self.global_step % update_freq != 0:
            return None

        # Extract old_log_probs and entropy from flat batch (step-level)
        old_log_probs = flat.batch.get("old_log_probs", None) if flat.batch is not None else None
        entropy = flat.batch.get("entropy", None) if flat.batch is not None else None

        # Get trace_index mapping (reordered by balancing, but values still valid)
        trace_index = flat.non_tensor_batch.get("trace_index", None) if flat.non_tensor_batch is not None else None

        # Get update strategy from config
        strategy = getattr(self.config.algorithm, 'dynamic_hashmap_update_strategy', 'shortest_step')

        logging.debug(f"[DynamicHashMap] Updating hashmap (strategy={strategy}, old_log_probs available={old_log_probs is not None}, entropy available={entropy is not None}, trace_index available={trace_index is not None})")

        update_stats = self.trace_replacement_service.update_expert_hashmap(
            batch=batch,
            flat=flat,
            trace_index=trace_index,
            global_step=self.global_step,
            old_log_probs=old_log_probs,
            entropy=entropy,
            strategy=strategy
        )

        if update_stats.get("num_updates", 0) > 0:
            # =====================================================================
            # Expert Hashmap Update Metrics (专家轨迹缓存更新指标)
            # =====================================================================
            # expert_hashmap_updates/total_updated: 本轮更新的任务数(新增+替换)
            #                                       Number of tasks updated this round (new + replaced)
            # expert_hashmap_updates/newly_added: 新加入hashmap的任务数
            #                                     Number of newly added tasks to hashmap
            # expert_hashmap_updates/replaced: 被更好轨迹替换的任务数
            #                                  Number of tasks replaced with better traces
            # expert_hashmap_updates/successful_candidates: 本轮有成功轨迹的任务数
            #                                               Number of tasks with successful traces this round
            # expert_hashmap_updates/selection_strategy: 选择策略 (0=shortest_step, 1=highest_oldlogprob, 2=lowest_entropy, 3=random)
            #                                            Selection strategy (0=shortest_step, 1=highest_oldlogprob, 2=lowest_entropy, 3=random)
            # =====================================================================
            # Map strategy to numeric value for logging
            strategy_value = {"shortest_step": 0.0, "highest_oldlogprob": 1.0, "lowest_entropy": 2.0, "random": 3.0}.get(strategy, 0.0)
            hashmap_metrics = {
                "expert_hashmap_updates/total_updated": update_stats["num_updates"],
                "expert_hashmap_updates/newly_added": update_stats["num_new_tasks"],
                "expert_hashmap_updates/replaced": update_stats["num_replaced_tasks"],
                "expert_hashmap_updates/successful_candidates": update_stats["num_tasks_with_success"],
                "expert_hashmap_updates/selection_strategy": strategy_value,
            }
            all_metrics.update(hashmap_metrics)
            self.logger.log(hashmap_metrics, step=self.global_step)

            # Persist hashmap state after successful updates
            self._persist_dynamic_hashmap()

            return update_stats

        return None

    def _persist_dynamic_hashmap(self) -> None:
        """Persist dynamic hashmap state to disk after updates."""
        if not self.dynamic_hashmap_enabled or self.expert_hashmap is None:
            return

        if self.dynamic_hashmap_state_path is None:
            return

        try:
            success = self.expert_hashmap.save_state(str(self.dynamic_hashmap_state_path))
            if success:
                size_info = self.expert_hashmap.get_state_size_info()
                logging.info(
                    f"[DynamicHashMap] Persisted state: "
                    f"{size_info['num_traces']} traces, "
                    f"{size_info['total_steps']} steps"
                )
        except Exception as e:
            logging.error(f"[DynamicHashMap] Failed to persist state: {e}")
            # Non-fatal: continue training even if persist fails

    def update_reward_metrics(self, batch: DataProto, metrics: Dict[str, Any]):
        # Get task_ids
        task_ids = batch.non_tensor_batch.get("task_id", [])
        # Convert numpy array to list if necessary to avoid unhashable type error
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()
        task_id_set = set(task_ids)
        valid_task_id_set = set()

        reward_stds_list = []
        for task_id in task_id_set:
            reward_in_group = batch.batch["rewards"][batch.non_tensor_batch["task_id"] == task_id]
            # compute std in gruop
            reward_std = reward_in_group.std().item()
            reward_stds_list.append(reward_std)

        num_invalid_group = len([x_std for x_std in reward_stds_list if x_std < 0.01])
        print(f"num_invalid_group: {num_invalid_group}/{len(reward_stds_list)} | reward_stds_list: {reward_stds_list}")

        # we combine with rule-based rm
        reward_tensor = batch.batch["rewards"]
        # Convert any tensor entries to plain Python lists so that np.mean works correctly
        reward_metrics_raw = {
            "reward_tensor": reward_tensor,  # keep tensor for .tolist below
            "reward_std": reward_stds_list,
            "num_invalid_group": num_invalid_group,
            "traj_reward": batch.batch["eval_results"],
            "foramt_reward": batch.batch["format_rewards"],
        }

        # Ensure every value fed to reduce_metrics is a NumPy-compatible list/array
        reward_metrics_sanitised = {}
        for k, v in reward_metrics_raw.items():
            if isinstance(v, torch.Tensor):
                reward_metrics_sanitised[k] = v.detach().cpu().tolist()
            else:
                reward_metrics_sanitised[k] = v

        reward_metrics = {f"reward/{key}": value for key, value in reduce_metrics(reward_metrics_sanitised).items()}
        metrics.update(reward_metrics)

    def compute_expert_task_metrics(self, batch: DataProto) -> Dict[str, Any]:
        """计算当前batch中专家任务的指标 / Compute metrics for expert tasks in the batch.

        专家任务 (Expert Tasks):
            从 data.expert_task_ids_file 配置的文件加载的任务ID集合
            Task IDs loaded from file configured via data.expert_task_ids_file
            这些任务有专家轨迹存储在expert hashmap中
            These tasks have expert traces stored in expert hashmap

        计算规则 (Computation Rules):
            - 只统计on-policy轨迹 (is_expert_trace=False)
              Only counts on-policy traces (is_expert_trace=False)
            - 成功定义为 eval_result >= 0.9
              Success defined as eval_result >= 0.9
            - 统计唯一任务ID数，不是轨迹数
              Counts unique task IDs, not individual traces

        Returns:
            Dict with the following metrics:

            tracked_expert_tasks/count_with_onpolicy_data:
                当前batch中有on-policy轨迹的专家任务数
                Number of expert tasks (from data.expert_task_ids_file) with on-policy traces in current batch

            tracked_expert_tasks/count_with_success:
                至少有一个on-policy轨迹成功(eval_result>=0.9)的专家任务数
                Number of expert tasks with at least one successful on-policy trace

            tracked_expert_tasks/success_rate:
                成功任务占比 = count_with_success / count_with_onpolicy_data
                Success rate = count_with_success / count_with_onpolicy_data

        Note:
            这些metrics在训练前计算，反映的是进入train()的batch的情况
            These metrics are computed before training, reflecting the batch entering train()
        """
        if not self.expert_task_ids:
            return {}

        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        # Use ORIGINAL eval_results (before trace replacement) to get true on-policy success
        # After trace replacement, eval_results for replaced traces shows expert performance,
        # but we want to measure model's actual on-policy success rate
        if "original_eval_results" in batch.non_tensor_batch:
            eval_results = batch.non_tensor_batch["original_eval_results"]
        else:
            eval_results = batch.batch.get("eval_results", torch.zeros(len(batch)))
        if hasattr(eval_results, 'numpy'):
            eval_results = eval_results.numpy()

        # Get is_expert_trace to filter out off-policy (injected) traces
        is_expert_trace = batch.non_tensor_batch.get("is_expert_trace", None)
        if is_expert_trace is None:
            is_expert_trace = np.zeros(len(batch), dtype=bool)
        elif hasattr(is_expert_trace, 'tolist'):
            is_expert_trace = np.array(is_expert_trace)

        # Group by unique task_id: collect on-policy eval_results per task
        task_onpolicy_results = {}  # task_id -> list of on-policy eval_results
        for i, tid in enumerate(task_ids):
            if tid not in self.expert_task_ids:
                continue
            if is_expert_trace[i]:
                # Skip off-policy (injected) traces
                continue
            if tid not in task_onpolicy_results:
                task_onpolicy_results[tid] = []
            task_onpolicy_results[tid].append(eval_results[i])

        # Count unique expert tasks with on-policy traces
        expert_count = len(task_onpolicy_results)

        if expert_count == 0:
            return {
                "tracked_expert_tasks/count_with_onpolicy_data": 0,
                "tracked_expert_tasks/count_with_success": 0,
                "tracked_expert_tasks/success_rate": 0.0,
            }

        # A task is successful if ANY of its on-policy traces succeeded (eval_result >= 0.9)
        success_count = sum(
            1 for results in task_onpolicy_results.values()
            if any(r >= 0.9 for r in results)
        )
        success_rate = success_count / expert_count

        return {
            "tracked_expert_tasks/count_with_onpolicy_data": expert_count,
            "tracked_expert_tasks/count_with_success": success_count,
            "tracked_expert_tasks/success_rate": success_rate,
        }

    def train(self, batch, save_checkpoint: bool = True) -> str:
        """
        Executes a single PPO training step via the step-GRPO pipeline.

        Args:
            batch: A DataProto object produced by RolloutTaskManager
            save_checkpoint: Whether to save checkpoint after training (default: True).

        Returns:
            Relative checkpoint path (str) if a checkpoint is saved on this call, otherwise None.
        """
        from verl.protocol import DataProto

        if not isinstance(batch, DataProto):
            raise TypeError(f"train() expected a DataProto object, but got {type(batch)}")

        # Increment global step counter
        self.global_step += 1

        return self._train_step_grpo(batch, save_checkpoint)

    def _train_step_grpo(self, batch, save_checkpoint: bool = True) -> str:
        """
        Step-GRPO training mode - PPO ONLY (no SFT logic).

        For PPO+SFT, TaskManager calls train_with_sft() directly.

        Supports:
        - Worker reconstruction
        - Trace replacement & hashmap (via _preprocess_ppo_batch + _update_dynamic_hashmap)
        """
        from verl.trainer.metrics import compute_step_grpo_metrics

        num_trajectories = len(batch)
        logging.info(f"[Step-GRPO] Received in-memory DataProto for training – size: {num_trajectories} trajectories.")

        # Log task configuration details for debugging
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if len(task_ids) > 0:
            if hasattr(task_ids, 'tolist'):
                task_ids = task_ids.tolist()
            unique_task_ids = set(task_ids)
            logging.info(
                f"[Step-GRPO] Training on {len(unique_task_ids)} unique task IDs: {list(unique_task_ids)[:5]}{'...' if len(unique_task_ids) > 5 else ''}"
            )

        # =====================================================================
        # STEP 1: PPO preprocessing: trace_replacement → flatten → pad → balance → old_log_probs
        # NOTE: Hashmap update is now in STEP 3.5 (after training, when old_log_probs available)
        # =====================================================================
        use_reconstruction = getattr(self.config.worker.actor, 'use_obs_messages_reconstruction', False)
        flat, _ = self._preprocess_ppo_batch(batch, use_reconstruction=use_reconstruction)

        # Assertions: verify batch integrity after preprocessing
        # 1. original_eval_results should be saved (in-place modification)
        assert "original_eval_results" in batch.non_tensor_batch, \
            "[Step-GRPO] original_eval_results not found in batch - in-place modification failed"
        # 2. batch should still have nested structure (not flattened)
        #    In nested structure, obs_messages[0] is a list of steps, not a single step
        if "obs_messages" in batch.non_tensor_batch and len(batch) > 0:
            first_trace_obs = batch.non_tensor_batch["obs_messages"][0]
            assert isinstance(first_trace_obs, list), \
                f"[Step-GRPO] batch appears to be flattened - obs_messages[0] should be list, got {type(first_trace_obs)}"
        # 3. flat should be step-level (different length than trace-level batch)
        logging.info(f"[Step-GRPO] Batch integrity check: trace-level batch={len(batch)}, step-level flat={len(flat)}")

        # =====================================================================
        # STEP 2: Actor update (PPO only - no SFT)
        # =====================================================================
        all_metrics = {}
        timing_metrics = {}

        with _timer("step", timing_metrics):
            for ppo_epoch_idx in range(self.config.worker.actor.ppo_epochs):
                with _timer("update_actor", timing_metrics):
                    actor_output = self.actor_rollout_wg.update_actor(flat)

                    # Handle worker reconstruction mode: old_log_probs and entropy are in batch
                    if use_reconstruction and actor_output.batch is not None and "old_log_probs" in actor_output.batch:
                        logging.info(f"[Step-GRPO][Worker Reconstruction] Received old_log_probs from workers (shape: {actor_output.batch['old_log_probs'].shape})")
                        flat.batch["old_log_probs"] = actor_output.batch["old_log_probs"]

                        # Also add entropy to flat.batch for metrics computation
                        if "entropy" in actor_output.batch:
                            flat.batch["entropy"] = actor_output.batch["entropy"]
                            logging.info(f"[Step-GRPO][Worker Reconstruction] Received entropy from workers (shape: {actor_output.batch['entropy'].shape})")

                    actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                    all_metrics.update(actor_metrics)

        # =====================================================================
        # STEP 2.5: Reorder flat batch to original chronological order
        # =====================================================================
        # This ensures all downstream consumers (metrics, hashmap update, trajectory logging)
        # see steps in chronological order, simplifying their logic
        from verl.trainer.processing.stepwise_flatten import reorder_flat_batch_to_original
        flat = reorder_flat_batch_to_original(flat)
        logging.info("[Step-GRPO] Reordered flat batch to chronological order")

        # =====================================================================
        # STEP 3: Compute step-GRPO metrics
        # =====================================================================
        try:
            enable_trace_replacement = getattr(self.config.algorithm, 'enable_trace_replacement', False)
            enable_luffy = getattr(self.config.algorithm, 'luffy_mode', False)
            use_off_policy_metrics = enable_trace_replacement or enable_luffy

            logging.info(f"[Step-GRPO] Computing metrics (trace_replacement={enable_trace_replacement}, luffy={enable_luffy})")
            step_grpo_metrics = compute_step_grpo_metrics(
                flat=flat,
                batch=batch,
                enable_trace_replacement=use_off_policy_metrics
            )
            all_metrics.update(step_grpo_metrics)
            logging.info(f"[Step-GRPO] Successfully computed {len(step_grpo_metrics)} metrics")
        except Exception as e:
            logging.error(f"[Step-GRPO] Failed to compute metrics: {e}", exc_info=True)

        # =====================================================================
        # STEP 3.5: Dynamic hashmap update (after training, using flat batch for mapping)
        # =====================================================================
        hashmap_update_stats = self._update_dynamic_hashmap(
            batch=batch,
            flat=flat,
            all_metrics=all_metrics
        )

        # =====================================================================
        # STEP 4: Finalize - timing, logging, checkpoint
        # =====================================================================
        self._add_timing_to_metrics(timing_metrics, all_metrics, "Step-GRPO")

        # Add expert task metrics
        expert_metrics = self.compute_expert_task_metrics(batch)
        all_metrics.update(expert_metrics)
        if expert_metrics.get("tracked_expert_tasks/count_with_onpolicy_data", 0) > 0:
            logging.info(f"[Step-GRPO] Expert tasks: {expert_metrics['tracked_expert_tasks/count_with_onpolicy_data']}, "
                         f"success: {expert_metrics['tracked_expert_tasks/count_with_success']}, "
                         f"rate: {expert_metrics['tracked_expert_tasks/success_rate']:.2%}")

        # Add content-filtered trace metric from rollout (language/foreign chars/emoji issues)
        if batch.meta_info is not None:
            num_content_filtered = batch.meta_info.get("num_content_filtered_traces", 0)
            all_metrics["rollout/num_content_filtered_traces"] = num_content_filtered
            if num_content_filtered > 0:
                logging.info(f"[Step-GRPO] Content-filtered traces: {num_content_filtered}")

        # =====================================================================
        # Solved Tasks Metrics (当前batch中完成的任务 / Tasks completed in current batch)
        # =====================================================================
        # 严格定义（与TaskFilter一致）: 一个任务的**所有rollouts**都>=0.9才算fully mastered
        # Strict definition (consistent with TaskFilter): ALL rollouts of a task must be >= 0.9
        #
        # curriculum/num_fully_mastered_tasks: 所有rollouts都>=0.9的任务数
        #                                      Number of tasks where ALL rollouts >= 0.9
        # curriculum/fully_mastered_task_ids: 完全掌握任务的ID列表(逗号分隔)
        #                                     Comma-separated list of fully mastered task IDs
        # =====================================================================
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()
        eval_results = batch.batch.get("eval_results", torch.zeros(len(batch)))
        if hasattr(eval_results, 'numpy'):
            eval_results = eval_results.numpy()

        # Group rollouts by task_id
        from collections import defaultdict
        task_to_eval_results = defaultdict(list)
        for i, tid in enumerate(task_ids):
            task_to_eval_results[str(tid)].append(eval_results[i])

        # A task is "solved" only if ALL its rollouts in this batch are >= threshold
        solved_task_threshold = getattr(self.config.algorithm, 'solved_task_threshold', 0.9)
        unique_solved_task_ids = sorted([
            task_id for task_id, results in task_to_eval_results.items()
            if all(r >= solved_task_threshold for r in results)
        ])

        if unique_solved_task_ids:
            # Log as comma-separated string for wandb text logging
            all_metrics["curriculum/fully_mastered_task_ids"] = ", ".join(unique_solved_task_ids)
            all_metrics["curriculum/num_fully_mastered_tasks"] = len(unique_solved_task_ids)
            logging.info(f"[Step-GRPO] Fully mastered {len(unique_solved_task_ids)} tasks (all rollouts >= {solved_task_threshold}): {unique_solved_task_ids[:5]}{'...' if len(unique_solved_task_ids) > 5 else ''}")

        # Log rollout trajectories to table (per-trajectory reward, logprob, entropy)
        # Only extract trajectory data if logging is enabled or expert hashmap updates need it
        log_rollout_trajectories = getattr(self.config.trainer, 'log_rollout_trajectories', False)
        need_expert_traces = hashmap_update_stats and self.expert_task_ids

        # Build expert trace filter if needed
        expert_trace_filter = None
        if need_expert_traces:
            expert_trace_filter = {
                (t["task_id"], t["trace_idx"])
                for t in hashmap_update_stats.get("updated_tasks", [])
            }

        if log_rollout_trajectories:
            # Extract all trajectories for rollout table logging
            trajectories = self._extract_trajectory_data(
                batch=batch,
                flat=flat,
                old_log_probs=flat.batch.get("old_log_probs", None) if flat.batch is not None else None,
                entropy=flat.batch.get("entropy", None) if flat.batch is not None else None,
                trace_filter=None  # Extract all
            )

            if trajectories:
                # Filter to one success and one fail trace per task
                from collections import defaultdict
                task_traces = defaultdict(lambda: {"success": None, "fail": None})
                for traj in trajectories:
                    task_id = traj.get("task_id", "")
                    eval_result = traj.get("eval_result", 0.0)
                    if eval_result >= 0.9:
                        if task_traces[task_id]["success"] is None:
                            task_traces[task_id]["success"] = traj
                    else:
                        if task_traces[task_id]["fail"] is None:
                            task_traces[task_id]["fail"] = traj

                filtered_trajectories = []
                for task_id, traces in task_traces.items():
                    if traces["success"] is not None:
                        filtered_trajectories.append(traces["success"])
                    if traces["fail"] is not None:
                        filtered_trajectories.append(traces["fail"])

                self.logger.log_rollout_trajectories(filtered_trajectories, self.global_step)
                logging.info(f"[Step-GRPO] Logged {len(filtered_trajectories)} trajectories to rollout table (1 success + 1 fail per task)")

                # =====================================================================
                # Expert Hashmap Updates Table (专家缓存更新详情表格)
                # =====================================================================
                # Also log expert traces from already-extracted trajectories
                if expert_trace_filter:
                    expert_cache_traces = [
                        t for t in trajectories
                        if (t.get("task_id"), t.get("trace_idx")) in expert_trace_filter
                    ]
                    if expert_cache_traces:
                        self.logger.log_expert_task_traces(expert_cache_traces, self.global_step)
                        logging.info(f"[Step-GRPO] Logged {len(expert_cache_traces)} expert task traces to cache update table")

        elif expert_trace_filter:
            # Only extract expert traces (more efficient when rollout logging disabled)
            # =====================================================================
            # Expert Hashmap Updates Table (专家缓存更新详情表格)
            # =====================================================================
            # expert_hashmap_updates/trace_details_table: WandB表格，记录更新到expert hashmap的轨迹详情
            #                                             WandB table logging traces that updated expert hashmap
            # 表格列 (Table columns):
            #   - step: 训练步数 / Training step
            #   - task_id: 任务ID / Task ID
            #   - num_steps: 轨迹步数 / Number of steps in trace
            #   - reward: 奖励值 / Reward value
            #   - eval_result: 评估分数(0-1) / Evaluation score (0-1)
            #   - avg_logprob: 平均对数概率 / Average log probability
            #   - avg_entropy: 平均熵值 / Average entropy
            #   - responses: 所有步骤的响应文本 / Response text from all steps
            # =====================================================================
            expert_cache_traces = self._extract_trajectory_data(
                batch=batch,
                flat=flat,
                old_log_probs=flat.batch.get("old_log_probs", None) if flat.batch is not None else None,
                entropy=flat.batch.get("entropy", None) if flat.batch is not None else None,
                trace_filter=expert_trace_filter  # Only extract expert traces
            )
            if expert_cache_traces:
                self.logger.log_expert_task_traces(expert_cache_traces, self.global_step)
                logging.info(f"[Step-GRPO] Logged {len(expert_cache_traces)} expert task traces to cache update table")

        # Log probability histograms for LUFFY analysis (if enabled)
        prob_histogram_enabled = getattr(self.config.trainer, 'prob_histogram_enabled', False)
        prob_histogram_freq = getattr(self.config.trainer, 'prob_histogram_freq', 10)
        if prob_histogram_enabled and self.global_step % prob_histogram_freq == 0:
            task_prob_data = self._extract_prob_histograms(
                batch=batch,
                flat=flat,
                old_log_probs=flat.batch.get("old_log_probs", None) if flat.batch is not None else None
            )
            if task_prob_data:
                self.logger.log_prob_histograms(task_prob_data, self.global_step)
                logging.info(f"[Step-GRPO] Logged probability histograms for {len(task_prob_data)} tasks")

        return self._finalize_training_step(all_metrics, save_checkpoint, "Step-GRPO")

    def train_with_sft(
        self,
        ppo_batch: DataProto,
        sft_batch: DataProto,
        save_checkpoint: bool = True
    ) -> Optional[str]:
        """
        Combined PPO + SFT training.

        This function contains ALL PPO+SFT logic extracted from _train_step_grpo().
        Called directly by TaskManager when PPO+SFT mode is enabled.

        TaskManager routing:
        - PPO-only mode      → train() → _train_step_grpo()
        - PPO+SFT mode       → train_with_sft() directly (this function)
        - SFT-only mode      → train_sft_only() directly

        Args:
            ppo_batch: PPO training data (trace-level, will be flattened + preprocessed)
            sft_batch: SFT training data (step-level, NOT yet padded - will be padded here)
            save_checkpoint: Whether to save checkpoint after training

        Returns:
            Checkpoint path if saved, otherwise None
        """
        from verl.trainer.metrics import compute_step_grpo_metrics

        # Increment global step counter
        self.global_step += 1
        logging.info(f"[PPO+SFT] Starting combined training for step {self.global_step}")
        logging.info(f"[PPO+SFT] PPO batch: {len(ppo_batch)} trajectories, SFT batch: {len(sft_batch)} samples")

        all_metrics = {}
        timing_metrics = {}

        # 1. Preprocess PPO batch: trace_replacement → hashmap_update → flatten → pad → balance → old_log_probs
        use_reconstruction = getattr(self.config.worker.actor, 'use_obs_messages_reconstruction', False)
        flat, _ = self._preprocess_ppo_batch(ppo_batch, use_reconstruction=use_reconstruction)

        # 2. Prepare SFT batch: pad only
        sft_batch, _ = self._prepare_sft_batch(sft_batch)

        # 3. Actor update with SFT
        with _timer("step", timing_metrics):
            for ppo_epoch_idx in range(self.config.worker.actor.ppo_epochs):
                with _timer("update_actor", timing_metrics):
                    actor_output = self.actor_rollout_wg.update_actor_with_sft(flat, sft_batch)

                    # Handle worker reconstruction mode: old_log_probs and entropy are in batch
                    if use_reconstruction and actor_output.batch is not None and "old_log_probs" in actor_output.batch:
                        logging.info(f"[PPO+SFT][Worker Reconstruction] Received old_log_probs from workers (shape: {actor_output.batch['old_log_probs'].shape})")
                        flat.batch["old_log_probs"] = actor_output.batch["old_log_probs"]
                        # Also add entropy to flat.batch for compute_step_grpo_metrics
                        if "entropy" in actor_output.batch:
                            flat.batch["entropy"] = actor_output.batch["entropy"]
                            logging.info(f"[PPO+SFT][Worker Reconstruction] Received entropy from workers (shape: {actor_output.batch['entropy'].shape})")

                    actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                    all_metrics.update(actor_metrics)

        # 4. Compute step-GRPO metrics
        try:
            enable_trace_replacement = getattr(self.config.algorithm, 'enable_trace_replacement', False)
            enable_luffy = getattr(self.config.algorithm, 'luffy_mode', False)
            use_off_policy_metrics = enable_trace_replacement or enable_luffy

            logging.info(f"[PPO+SFT] Computing metrics (trace_replacement={enable_trace_replacement}, luffy={enable_luffy})")
            step_grpo_metrics = compute_step_grpo_metrics(
                flat=flat,
                batch=ppo_batch,
                enable_trace_replacement=use_off_policy_metrics
            )
            all_metrics.update(step_grpo_metrics)
            logging.info(f"[PPO+SFT] Successfully computed {len(step_grpo_metrics)} metrics")
        except Exception as e:
            logging.error(f"[PPO+SFT] Failed to compute metrics: {e}", exc_info=True)

        # 5. Finalize
        self._add_timing_to_metrics(timing_metrics, all_metrics, "PPO+SFT")
        return self._finalize_training_step(all_metrics, save_checkpoint, "PPO+SFT")

    def train_sft_only(self, sft_batch: DataProto, save_checkpoint: bool = False) -> Optional[str]:
        """
        Train ONLY on SFT data (no PPO, no rollout interaction).
        Pure supervised fine-tuning for testing/baseline purposes.

        Called directly by TaskManager when SFT-only mode is enabled.

        Args:
            sft_batch: DataProto containing expert demonstrations (will be padded)
            save_checkpoint: Whether to save checkpoint after training (default: False for faster iteration)

        Returns:
            Checkpoint path if saved, otherwise None
        """
        # Increment global step counter
        self.global_step += 1
        logging.info(f"[SFT-Only] Starting training step {self.global_step}")

        # Validate input
        if not isinstance(sft_batch, DataProto):
            raise TypeError(f"train_sft_only() expected a DataProto object, but got {type(sft_batch)}")

        logging.info(f"[SFT-Only] Received SFT batch with {len(sft_batch)} expert steps")

        all_metrics = {}
        timing_metrics = {}

        # =====================================================================
        # STEP 1: Prepare SFT batch: pad to world_size
        # =====================================================================
        sft_batch, _ = self._prepare_sft_batch(sft_batch)

        # =====================================================================
        # STEP 2: SFT-only actor update
        # =====================================================================
        with _timer("step", timing_metrics):
            with _timer("update_actor", timing_metrics):
                actor_output = self.actor_rollout_wg.update_actor_sft_only(sft_batch)
                actor_metrics = reduce_metrics(actor_output.non_tensor_batch)
                all_metrics.update(actor_metrics)

        # =====================================================================
        # STEP 3: Finalize - timing, logging, checkpoint
        # =====================================================================
        self._add_timing_to_metrics(timing_metrics, all_metrics, "SFT-Only")
        return self._finalize_training_step(all_metrics, save_checkpoint, "SFT-Only")

    def _barrier_with_timeout(self, timeout_seconds: int = 600, operation_name: str = "checkpoint") -> bool:
        """
        Execute a distributed barrier with timeout to prevent indefinite hangs.

        Uses dist.monitored_barrier() which provides better error messages and
        timeout support compared to regular dist.barrier().

        Args:
            timeout_seconds: Maximum time to wait for all ranks (default: 600s = 10min)
            operation_name: Name of the operation for logging purposes

        Returns:
            True if barrier succeeded, False if it timed out or failed
        """
        if not dist.is_initialized():
            return True

        rank = dist.get_rank()
        world_size = dist.get_world_size()

        try:
            logging.info(f"[Rank {rank}] Entering barrier for {operation_name} (timeout={timeout_seconds}s, world_size={world_size})")

            # Use monitored_barrier which provides better timeout handling and error messages
            # It will raise RuntimeError if timeout is exceeded
            dist.monitored_barrier(
                timeout=timedelta(seconds=timeout_seconds),
                wait_all_ranks=True  # Wait for all ranks, not just rank 0
            )

            logging.info(f"[Rank {rank}] Barrier completed successfully for {operation_name}")
            return True

        except RuntimeError as e:
            # Timeout or other barrier failure
            error_msg = str(e)
            logging.error(f"[Rank {rank}] Barrier FAILED for {operation_name}: {error_msg}")
            logging.error(f"[Rank {rank}] This usually means one or more ranks crashed or hung during {operation_name}")
            logging.error(f"[Rank {rank}] Check logs from ALL ranks to identify the failing process")

            # Log additional diagnostic info
            try:
                import socket
                hostname = socket.gethostname()
                logging.error(f"[Rank {rank}] Running on host: {hostname}")
            except Exception:
                pass

            # Re-raise to propagate the error - caller should handle this
            raise RuntimeError(f"Barrier timeout after {timeout_seconds}s for {operation_name}. "
                             f"Rank {rank}/{world_size} completed but others did not. "
                             f"Original error: {error_msg}")

        except Exception as e:
            logging.error(f"[Rank {rank}] Unexpected error in barrier for {operation_name}: {e}")
            raise

    def _save_checkpoint_phase1(self) -> dict:
        """
        Phase 1: Save FSDP locally, merge, and upload MERGED checkpoint only.
        This phase completes quickly so rollout can start ASAP.

        For Azure backend:
            - Save FSDP locally for recovery
            - Merge checkpoint locally
            - Upload ONLY merged checkpoint to Azure
        For filesystem backend:
            - Keep original logic unchanged (full save in phase1)

        Returns:
            dict with checkpoint info for phase2:
            {
                'azure_path': str,           # Path for rollout detection
                'fsdp_local_path': str,      # Local FSDP path for phase2 upload
                'upload_fsdp': bool,         # Whether FSDP should be uploaded in phase2
                'is_azure': bool,            # Whether Azure backend is used
            }
        """
        logging.info(f"[Phase1] Saving model parameters for rollout cluster after global_step {self.global_step}...")

        # Determine checkpoint path based on storage backend
        if self.config.storage.backend == "azure":
            # For Azure backend, save FSDP locally first
            fsdp_recovery_dir = getattr(self.config.checkpoint, 'fsdp_recovery_dir', '/mnt/local_fsdp_checkpoints') if hasattr(self.config, 'checkpoint') else '/mnt/local_fsdp_checkpoints'
            Path(fsdp_recovery_dir).mkdir(parents=True, exist_ok=True)

            # Local FSDP checkpoint path
            local_fsdp_path = f"{fsdp_recovery_dir}/global_step_{self.global_step}"

            # Get max checkpoints to keep from config
            fsdp_max_keep = getattr(self.config.checkpoint, 'fsdp_max_keep', 3) if hasattr(self.config, 'checkpoint') else 3

            # Save FSDP checkpoint locally (with optimizer for recovery) and cleanup old ones
            logging.info(f"[Phase1] Saving FSDP checkpoint locally to {local_fsdp_path}, keeping latest {fsdp_max_keep}")
            self.actor_rollout_wg.save_local_checkpoint(local_fsdp_path, save_optimizer=True, max_checkpoints_to_keep=fsdp_max_keep)

            # Save critic if it exists
            if hasattr(self, 'use_critic') and self.use_critic and hasattr(self, 'critic_wg'):
                logging.info("[Phase1] Saving critic checkpoint locally with cleanup")
                self.critic_wg.save_local_checkpoint(local_fsdp_path, save_optimizer=True, max_checkpoints_to_keep=fsdp_max_keep)

            # Save ref_policy if it exists
            if hasattr(self, 'use_reference_policy') and self.use_reference_policy and hasattr(self, 'ref_policy_wg'):
                logging.info("[Phase1] Saving ref_policy checkpoint locally with cleanup")
                self.ref_policy_wg.save_local_checkpoint(local_fsdp_path, save_optimizer=False, max_checkpoints_to_keep=fsdp_max_keep)

            # Synchronize all ranks to ensure checkpoint saving is complete (with timeout)
            self._barrier_with_timeout(
                timeout_seconds=300,  # 5 min for local FSDP save
                operation_name="local_fsdp_checkpoint_save"
            )

            # Ensure checkpoint directory exists
            Path(local_fsdp_path).mkdir(parents=True, exist_ok=True)

            # Note: SUCCESS marker is deprecated - Azure backend uses .UPLOADING marker for atomicity
            # The upload() method with atomic=True handles completion signaling automatically

            # Now merge and save checkpoint locally (no upload yet)
            azure_base_path = self.config.storage.get_checkpoint_path(f"global_step_{self.global_step}")
            logging.info(f"[Phase1] Merging checkpoint locally for: {azure_base_path}")

            # Save merged checkpoint locally (without optimizer for rollout)
            merged_local_path = self.actor_rollout_wg.save_merged_checkpoint(azure_base_path, save_optimizer=False)
            if isinstance(merged_local_path, list):
                print("merged_local_path is a list")
                merged_local_path = merged_local_path[0]

            logging.info(f"[Phase1] Merged checkpoint saved locally at: {merged_local_path}")

            # Determine whether to upload FSDP checkpoint in phase2
            upload_fsdp = getattr(self.config.checkpoint, 'upload_fsdp_to_azure', False) if hasattr(self.config, 'checkpoint') else False

            # Upload ONLY merged checkpoint to Azure (FSDP upload deferred to phase2)
            # This allows rollout to start immediately after this phase completes
            logging.info(f"[Phase1] Uploading MERGED checkpoint to Azure (FSDP deferred to phase2)")
            upload_results = self.actor_rollout_wg.upload_checkpoints(
                fsdp_local_path=None,  # Don't upload FSDP in phase1
                merged_local_path=merged_local_path,
                azure_base_path=azure_base_path,
                upload_fsdp=False  # FSDP upload deferred to phase2
            )
            logging.info(f"[Phase1] Upload results: {upload_results}")

            # Synchronize after merged upload (shorter timeout since only merged was uploaded)
            self._barrier_with_timeout(
                timeout_seconds=300,  # 5 min for merged upload
                operation_name="merged_checkpoint_upload"
            )

            # Return checkpoint info for phase2
            return {
                'azure_path': azure_base_path,
                'fsdp_local_path': local_fsdp_path,
                'upload_fsdp': upload_fsdp,
                'is_azure': True,
            }
        else:
            # For filesystem backend, keep original logic unchanged (complete in phase1)
            checkpoint_dir = Path(self.config.storage.filesystem.path) / self.config.storage.get_checkpoint_path(f"global_step_{self.global_step}")

            # Clean up existing directory
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = str(checkpoint_dir)
            # Get max checkpoints to keep from config
            fsdp_max_keep = getattr(self.config.checkpoint, 'fsdp_max_keep', 3) if hasattr(self.config, 'checkpoint') else 3
            # Save checkpoint with cleanup - all logic handled by checkpoint manager
            self.actor_rollout_wg.save_checkpoint(checkpoint_path, save_optimizer=False, max_checkpoints_to_keep=fsdp_max_keep)

            # Synchronize all ranks after checkpoint operations (with timeout)
            self._barrier_with_timeout(
                timeout_seconds=600,  # 10 min for full checkpoint operations
                operation_name="checkpoint_operations_complete"
            )

            # Handle post-save operations for filesystem backend
            if not dist.is_initialized() or dist.get_rank() == 0:
                self.storage.save_checkpoint_metadata(
                    global_step=self.global_step,
                    checkpoint_path=checkpoint_path,
                    checksum=None
                )

                # Clean up old checkpoints
                self._cleanup_old_checkpoints()

            # Return checkpoint info (no phase2 needed for filesystem)
            return {
                'azure_path': str(Path(checkpoint_path).relative_to(self.config.storage.filesystem.path)),
                'fsdp_local_path': None,
                'upload_fsdp': False,
                'is_azure': False,
            }

    def _save_checkpoint_phase2(self, checkpoint_info: dict) -> None:
        """
        Phase 2: Upload FSDP checkpoint to Azure and perform cleanup.
        Called AFTER batch publishing so rollout can start immediately.

        This phase handles:
        - Upload FSDP checkpoint to Azure (if configured)
        - Azure FSDP cleanup is handled automatically by upload_checkpoints()

        Args:
            checkpoint_info: Dict returned from _save_checkpoint_phase1()
        """
        # Skip phase2 for filesystem backend
        if not checkpoint_info.get('is_azure', False):
            logging.info("[Phase2] Filesystem backend - no phase2 operations needed")
            return

        # Skip if FSDP upload not configured
        if not checkpoint_info.get('upload_fsdp', False):
            logging.info("[Phase2] FSDP upload not configured - skipping phase2")
            return

        fsdp_local_path = checkpoint_info.get('fsdp_local_path')
        azure_base_path = checkpoint_info.get('azure_path')

        if not fsdp_local_path or not azure_base_path:
            logging.warning("[Phase2] Missing checkpoint paths - skipping FSDP upload")
            return

        logging.info(f"[Phase2] Uploading FSDP checkpoint to Azure (local: {fsdp_local_path})")

        # Upload FSDP checkpoint to Azure
        # The upload_checkpoints() method handles Azure FSDP cleanup automatically
        upload_results = self.actor_rollout_wg.upload_checkpoints(
            fsdp_local_path=fsdp_local_path,
            merged_local_path=None,  # Already uploaded in phase1
            azure_base_path=azure_base_path,
            upload_fsdp=True
        )
        logging.info(f"[Phase2] FSDP upload results: {upload_results}")

        # Synchronize after FSDP upload (with timeout)
        self._barrier_with_timeout(
            timeout_seconds=600,  # 10 min for FSDP upload
            operation_name="fsdp_checkpoint_upload"
        )

        logging.info("[Phase2] FSDP checkpoint upload and cleanup completed")

    def _save_model_for_rollout(self) -> str:
        """
        Legacy method that combines phase1 and phase2 for backward compatibility.

        For new code, prefer using _save_checkpoint_phase1() and _save_checkpoint_phase2()
        separately with batch publishing in between.

        Returns:
            checkpoint path string (azure_path)
        """
        # Execute both phases sequentially (original behavior)
        checkpoint_info = self._save_checkpoint_phase1()
        self._save_checkpoint_phase2(checkpoint_info)
        return checkpoint_info.get('azure_path', '')
    


    def _calculate_checksum(self, checkpoint_path: Path) -> str:
        """Calculate checksum for checkpoint directory to verify integrity."""
        import hashlib

        checksums = []
        for file_path in sorted(checkpoint_path.rglob("*.bin")):
            if file_path.is_file():
                with open(file_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                    checksums.append(f"{file_path.name}:{file_hash}")

        # Also include safetensors files
        for file_path in sorted(checkpoint_path.rglob("*.safetensors")):
            if file_path.is_file():
                with open(file_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                    checksums.append(f"{file_path.name}:{file_hash}")

        return hashlib.md5("".join(checksums).encode()).hexdigest()

    # ------------------------------------------------------------------
    # Override parent env-creation: async trainer does NOT need local env
    # workers because rollout cluster handles environment interaction.
    # This method is called inside RayPPOTrainer.__init__, so overriding
    # here prevents unnecessary resource checks and avoids requiring
    # custom Ray resource labels on trainer nodes.
    # ------------------------------------------------------------------

    def _create_envs(self):  # pylint: disable=method-hidden
        """No-op for asynchronous training cluster."""
        self.env_workers = []

    def _cleanup_old_checkpoints(self):
        """Clean up old checkpoints, keeping only the most recent N."""
        max_to_keep = getattr(self.config.storage, 'max_checkpoints_to_keep', 3)
        
        try:
            # List all checkpoint directories
            checkpoint_files = self.storage.list(self.config.storage.get_checkpoint_path(), "*")
            
            # Parse unique checkpoint steps
            checkpoints = set()
            for file_path in checkpoint_files:
                import re
                match = re.search(r'global_step_(\d+)(?:_merged)?', file_path)
                if match:
                    checkpoints.add(int(match.group(1)))
            
            checkpoints_list = sorted(list(checkpoints))
            
            if len(checkpoints_list) <= max_to_keep:
                return
            
            # Remove old checkpoints
            to_remove = checkpoints_list[:-max_to_keep]
            logging.info(f"Cleaning up {len(to_remove)} old checkpoints, keeping {max_to_keep}")
            
            for step in to_remove:
                for suffix in ["", "_merged"]:
                    checkpoint_path = self.config.storage.get_checkpoint_path(f"global_step_{step}{suffix}")
                    if self.storage.exists(checkpoint_path):
                        self.storage.delete(checkpoint_path)
                        logging.info(f"Deleted checkpoint: {checkpoint_path}")
        except Exception as e:
            logging.warning(f"Failed to cleanup old checkpoints: {e}")
    
    def _validate(self) -> Dict[str, Any]:
        """
        Override validation for async mode.
        Sends validation signal to rollout cluster instead of executing locally.
        """
        logging.info(f"Sending validation signal for global_step {self.global_step}")
        # Create validation signal file
        self.storage.save("", self.config.storage.get_validation_path(f"validate_step_{self.global_step}.signal"), "text")
        # Return empty metrics as validation will be handled by rollout cluster
        return {}

    def _aggregate_metrics(self, metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate metrics from multiple workers (simple averaging)"""
        if not metrics_list:
            return {}

        aggregated = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list if key in m]
            if values and isinstance(values[0], (int, float)):
                aggregated[key] = sum(values) / len(values)
            else:
                aggregated[key] = values[0]  # Take first value for non-numeric

        return aggregated
