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

"""Core rollout execution service."""

import base64
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any
import copy
import os

import numpy as np
from PIL import Image
import ray
import torch
from tensordict import TensorDict

from verl.protocol import DataProto, pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base.worker_group import WorkerGroup
from verl.task_manager.services.env_worker_pool import EnvWorkerPool
from verl.task_manager.services.k_round_processor import KRoundProcessor
from verl.task_manager.services.plan_injection_service import PlanInjectionService
from verl.trainer.config import PPOConfig
from verl.utils.osworld import OSWorldDataset, collate_fn_dataproto
from verl.utils.performance_decorators import performance_context

from fast_langdetect import detect


logger = logging.getLogger(__name__)


class RolloutService:
    """
    Core service for executing rollout tasks.
    
    This service handles the core rollout logic including environment interaction,
    action generation, reward calculation, and data preparation.
    """
    
    def __init__(
        self,
        config: PPOConfig,
        env_worker_pool: EnvWorkerPool,
        rollout_worker_group: WorkerGroup,
        k_round_processor: KRoundProcessor,
        tokenizer,
        processor,
    ):
        """
        Initialize RolloutService.

        Args:
            config: PPO configuration
            env_worker_pool: Pool of environment workers
            rollout_worker_group: Worker group for rollout
            k_round_processor: K-round batch processor
            tokenizer: Tokenizer for text processing
            processor: Processor for data preparation
        """
        self.config = config
        self.env_worker_pool = env_worker_pool
        self.rollout_worker_group = rollout_worker_group
        self.k_round_processor = k_round_processor
        self.tokenizer = tokenizer
        self.processor = processor

        if env_worker_pool is None:
            raise ValueError("env_worker_pool is required")

        # Initialize plan injection service if enabled
        self.plan_injection_service = None
        if getattr(self.config.worker.rollout, 'enable_retry_with_plan', False):
            self.plan_injection_service = PlanInjectionService(config, k_round_processor)
            logger.info("Plan injection service initialized")

        # Rollout configuration
        self.rollout_n = config.worker.rollout.n
        self.max_steps = config.env.max_steps
        self.num_rollout_workers = len(rollout_worker_group._workers)
        self.use_stepwise_logprob = getattr(self.config.worker.actor, "use_stepwise_logprob", False)

        logger.info(
            f"RolloutService initialized with {self.num_rollout_workers} rollout workers, "
            f"rollout_n={self.rollout_n}, max_steps={self.max_steps}"
        )
        logger.info(
            "Tokenizer ids: pad_token_id=%s eos_token_id=%s",
            getattr(self.tokenizer, "pad_token_id", None),
            getattr(self.tokenizer, "eos_token_id", None),
        )
    
    def execute_full_rollout(
        self, 
        task_configs: List[Dict],
        performance_logger: Optional[Any] = None,
        mode: str = 'training'
    ) -> DataProto:
        """
        Execute full rollout for a batch of tasks.
        
        This is the main entry point for rollout execution. It handles K-round
        processing and optional retry with plan injection.
        
        Args:
            task_configs: List of task configurations
            performance_logger: Optional performance logger
            mode: Execution mode ('training' or 'validation')
            
        Returns:
            DataProto containing rollout results
        """
        logger.info("Executing full rollout logic...")
        
        if not task_configs:
            raise ValueError("task_configs list cannot be empty")
        
        # Determine rollout_n based on mode
        rollout_n = 1 if mode == 'validation' else self.rollout_n

        # Phase 1: Execute main K-round processing
        logger.info(f"Phase 1: Main K-round processing (rollout_n={rollout_n})")
        initial_batch = self.k_round_processor.process_in_k_rounds(
            task_configs=task_configs,
            rollout_service=self,  # Pass entire service for secure reference
            rollout_n=rollout_n,
            sync_shapes=True,
            performance_logger=performance_logger,
            mode=mode  # Pass mode for generation config
        )

        # Phase 2: Apply retry with plan injection (training mode only)
        if mode == 'training' and getattr(self.config.worker.rollout, 'enable_retry_with_plan', False):
            logger.info("Phase 2: Retry with plan injection")
            batch = self._apply_retry_with_plan(
                initial_batch=initial_batch,
                task_configs=task_configs,
                rollout_n=rollout_n,
                performance_logger=performance_logger,
                mode=mode
            )
        else:
            batch = initial_batch

        logger.info("="*60)
        logger.info("Full rollout execution complete")
        logger.info("="*60)
        return batch
    
    def _execute_single_round(
        self,
        task_configs: List[Dict],
        round_idx: int,
        performance_logger: Optional[Any] = None,
        mode: str = 'training'
    ) -> DataProto:
        """
        Execute a single round of rollout processing.
        Expects `task_configs` to be expanded per rollout; no partial metadata used.

        Args:
            task_configs: Expanded list of task configurations for this round
            round_idx: Index of current round
            performance_logger: Optional performance logger
            mode: Processing mode ('training' or 'validation')

        Returns:
            DataProto containing round results
        """
        # Deterministic behavior: treat task_configs as already expanded to per-rollout items
        expanded_task_configs = task_configs
        rollout_n = 1 if mode == 'validation' else self.rollout_n

        num_required_envs = len(expanded_task_configs)

        # Validate environment capacity
        self.env_worker_pool.validate_capacity(
            num_required_envs,
            context=f"round {round_idx + 1}"
        )
        
        cur_env_workers = self.env_worker_pool.get_worker_subset(num_required_envs)
        
        # Setup performance monitoring for first worker
        perf_enabled = self._setup_performance_monitoring(
            task_configs, cur_env_workers, performance_logger
        )
        
        # Reset environments
        with performance_context(
            "env_preparation.task_config.environment_setup",
            "env_preparation",
            enabled=perf_enabled
        ):
            reset_outputs = ray.get([
                w.reset.remote(c) 
                for w, c in zip(cur_env_workers, expanded_task_configs)
            ])
        
        # Execute rollout steps
        env_outputs = reset_outputs
        format_rewards = [0.0] * num_required_envs
        eval_results_objects = [None] * num_required_envs
        
        step_records_map = None
        if self.use_stepwise_logprob:
            step_records_map = [[] for _ in range(num_required_envs)]

        with performance_context(
            "rollout_loop.total_execution",
            "rollout_execution",
            enabled=perf_enabled
        ):
            env_outputs, format_rewards, eval_results_objects = self._execute_rollout_steps(
                cur_env_workers,
                env_outputs,
                format_rewards,
                eval_results_objects,
                perf_enabled,
                step_records_map=step_records_map,
            )

        # Different flow for stepwise vs non-stepwise mode
        if self.use_stepwise_logprob and step_records_map is not None:
            # Stepwise mode: Only collect eval results, data is already in step_records
            _, eval_results = self._collect_results(
                cur_env_workers,
                env_outputs,
                eval_results_objects,
                perf_enabled,
                skip_train_dict=True  # Skip get_train_dict() - data in step_records!
            )

            # Build batch directly from step_records using nested list structure
            import time
            organize_start = time.time()

            batch = self._organize_stepwise_batch(
                step_records_map,
                eval_results,
                format_rewards,
                expanded_task_configs
            )
            logger.info(f"⏱️  _organize_stepwise_batch completed in {time.time() - organize_start:.3f}s")
        else:
            # Non-stepwise mode: Traditional flow with get_train_dict()
            process_results, eval_results = self._collect_results(
                cur_env_workers,
                env_outputs,
                eval_results_objects,
                perf_enabled,
                skip_train_dict=False  # Need get_train_dict() for non-stepwise
            )

            # Build final batch using traditional method
            batch = self._build_batch(
                process_results,
                eval_results,
                format_rewards,
                expanded_task_configs
            )
        
        # No partial rollout metadata is added to batches
        
        # Cleanup performance monitoring
        if perf_enabled and performance_logger:
            self._cleanup_performance_monitoring(
                cur_env_workers[0],
                performance_logger
            )
        
        logger.info(f"Round {round_idx + 1} execution complete")
        return batch
    
    def _execute_rollout_steps(
        self,
        cur_env_workers,
        env_outputs,
        format_rewards,
        eval_results_objects,
        perf_enabled,
        step_records_map=None,
    ):
        """
        Execute environment steps for rollout.

        Supports two modes:
        1. Async Dual-Pipeline (when use_stepwise_logprob=True AND enable_async_step_records=True):
           - Main thread: Light tokenization → vLLM → Env execution
           - Background thread: Full tokenization → Cache step records
           - ~25% speedup (850ms → 620ms per step)

        2. Original Synchronous (when enable_async_step_records=False OR use_stepwise_logprob=False):
           - Single thread: Full tokenization → vLLM → Cache → Env execution
           - Original behavior for compatibility/debugging
        """
        # Track env indices with bad format (multi-newlines or repetitive patterns)
        bad_format_envs = set()

        # Determine if async mode should be enabled
        use_async_pipeline = (
            self.use_stepwise_logprob
            and step_records_map is not None
            and getattr(self.config.worker.rollout, 'enable_async_step_records', True)
        )

        # Initialize async processor if using async pipeline
        async_processor = None
        if use_async_pipeline:
            from verl.task_manager.services.async_step_record_processor import AsyncStepRecordProcessor
            async_processor = AsyncStepRecordProcessor(
                self.tokenizer,
                self.processor,
                self.config,
                step_records_map
            )
            logger.info("Using async dual-pipeline for step-GRPO (fast tokenization + background caching)")
        else:
            if self.use_stepwise_logprob:
                logger.info("Using original synchronous flow for step-GRPO (enable_async_step_records=False)")
            else:
                logger.info("Using original synchronous flow (non-stepwise mode)")

        try:
            for step_idx in range(self.max_steps):
                is_done_stats = [out.get("is_done", False) for out in env_outputs]
                logger.info(
                    f"Step {step_idx}: {sum(is_done_stats)} / {len(cur_env_workers)} "
                    f"rollouts finished."
                )

                if all(is_done_stats):
                    logger.info(f"All environments finished at step {step_idx}.")
                    break

                # Get active environment outputs
                active_env_outputs = [o for i, o in enumerate(env_outputs) if not is_done_stats[i]]

                # === CONDITIONAL PATH: Async vs Sync ===

                # Prepare inputs for active environments
                with performance_context(
                    f"rollout_loop.step_{step_idx}.input_preparation",
                    "rollout_execution",
                    enabled=perf_enabled
                ):
                    if use_async_pipeline:
                        # ASYNC PATH: Lightweight tokenization only (~10ms)
                        vllm_batch, valid_env_idx, truncated_messages = self._prepare_vllm_inputs_minimal(active_env_outputs)
                    else:
                        # SYNC PATH: Full tokenization (~200ms)
                        vllm_batch, valid_env_idx, truncated_messages = self._prepare_vllm_inputs(active_env_outputs)

                    if not vllm_batch:
                        continue

                    vllm_batch_pad, pad_size = pad_dataproto_to_divisor(
                        vllm_batch, self.num_rollout_workers
                    )

                # Generate actions
                with performance_context(
                    f"rollout_loop.step_{step_idx}.model_inference",
                    "rollout_execution",
                    enabled=perf_enabled
                ):
                    action_batch_output = self.rollout_worker_group.generate_sequences(vllm_batch_pad)
                    action_batch_output = unpad_dataproto(action_batch_output, pad_size=pad_size)

                    # CRITICAL: Remove gather-level sentinel padding (-1) in main thread
                    # This MUST happen before:
                    # - Decoding response_texts (needed for env execution)
                    # - Submitting to async processor (needs cleaned data)
                    self._unpad_gather_padding_inplace(action_batch_output)

                response_texts = self.tokenizer.batch_decode(
                    action_batch_output.batch["responses"],
                    skip_special_tokens=True
                )

                # Check for bad format responses (multi-newlines or repetitive patterns)
                # Mark these envs to get format_reward = -0.5
                MAX_NEWLINES = 5
                for local_idx, (env_idx, response_text) in enumerate(zip(valid_env_idx, response_texts)):
                    newline_count = response_text.count('\n')
                    has_repetitive = self._has_repetitive_pattern(response_text)
                    if newline_count > MAX_NEWLINES or has_repetitive:
                        bad_format_envs.add(env_idx)
                        if newline_count > MAX_NEWLINES:
                            logger.debug(f"Env {env_idx} step {step_idx}: bad format (newlines={newline_count})")
                        if has_repetitive:
                            logger.debug(f"Env {env_idx} step {step_idx}: bad format (repetitive pattern)")

                # === CONDITIONAL CACHING: Async vs Sync ===
                if use_async_pipeline:
                    # ASYNC PATH: Submit for background processing (non-blocking)
                    # Background thread will do: full tokenization -> stitch -> cache step records

                    # Extract response_ids from minimal vLLM output (action_batch_output only has "responses")
                    response_ids = action_batch_output.batch["responses"]

                    # Submit to background with the SAME truncated messages that vLLM used
                    # truncated_messages is returned from _prepare_vllm_inputs_minimal() and contains
                    # the exact messages (after image truncation) that vLLM processed
                    async_processor.submit_step_for_processing(
                        step_idx,
                        truncated_messages,                # Same messages vLLM saw (already truncated)
                        valid_env_idx,
                        response_ids,                      # For background stitching
                        action_batch_output.meta_info or {}  # Metadata (eos_token_id, etc.)
                    )
                else:
                    # SYNC PATH: Cache immediately (blocking)
                    if self.use_stepwise_logprob and step_records_map is not None:
                        self._cache_step_record_slices(
                            step_records_map,
                            valid_env_idx,
                            vllm_batch,
                            action_batch_output,
                            env_outputs=active_env_outputs,  # For multi_modal_inputs (non-reconstruction mode)
                            truncated_obs_messages=truncated_messages,  # For obs_messages (reconstruction mode)
                        )

                # Execute actions in environments
                with performance_context(
                    f"rollout_loop.step_{step_idx}.action_execution",
                    "rollout_execution",
                    enabled=perf_enabled
                ):
                    valid_workers = [cur_env_workers[i] for i in valid_env_idx]
                    step_futures = [
                        w.step.remote(action)
                        for w, action in zip(valid_workers, response_texts)
                    ]
                    step_results = ray.get(step_futures)

                # Update environment outputs
                result_idx = 0
                for i, is_done in enumerate(is_done_stats):
                    if not is_done:
                        env_outputs[i] = step_results[result_idx]
                        if env_outputs[i]["is_done"]:
                            cur_env_idx = env_outputs[i]["env_idx"]
                            # Use -1.0 for bad format (multi-newlines or repetitive patterns)
                            # Note: final reward = eval_result + 0.5 * format_reward, so -1.0 becomes -0.5 contribution
                            if cur_env_idx in bad_format_envs:
                                format_rewards[cur_env_idx] = -1.0
                                logger.info(f"Env {cur_env_idx}: format_reward=-1.0 (bad format detected)")
                            else:
                                format_rewards[cur_env_idx] = env_outputs[i]["format_reward"]
                            eval_results_objects[cur_env_idx] = cur_env_workers[cur_env_idx].evaluate.remote()
                        result_idx += 1

                # BARRIER: Wait for this step's background processing to complete
                if use_async_pipeline:
                    async_processor.wait_for_step(step_idx)
                    logger.debug(f"Step {step_idx} background processing completed (barrier)")

            # === SYNCHRONIZATION POINT (Async mode only) ===
            if use_async_pipeline:
                # Wait for all background processing to complete
                logger.info("Rollout steps complete, waiting for background step record processing...")
                async_processor.wait_all()
                logger.info("All background step record processing complete")

        finally:
            # Cleanup async processor
            if async_processor:
                async_processor.shutdown()

        return env_outputs, format_rewards, eval_results_objects

    def _unpad_gather_padding_inplace(self, data: DataProto) -> None:
        """Strip gather sentinel (-1) by slicing per-sample, then repad minimally.

        Algorithm:
        - Determine per-sample valid lengths from a base key (prefer attention_mask else input_ids)
          by locating the first -1 from the end (i.e., count values != -1).
        - For each tensor key, slice each sample to its valid length along the last dim.
        - Repad all samples in the batch to the new max valid length with correct pad values
          so downstream ops see uniform shapes (no -1 remains).
        - Assert there is no -1 left in critical keys.
        """
        if data is None or data.batch is None:
            return

        batch = data.batch
        pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)

        # 1) For each tensor key, compute per-sample valid lengths from that key itself
        key_valid_lens: Dict[str, List[int]] = {}
        for key, tensor in list(batch.items()):
            if not isinstance(tensor, torch.Tensor):
                continue
            if tensor.dim() < 2:
                continue
            # valid positions are those not equal to -1 at the last dim
            mask = (tensor != -1)
            if tensor.dim() > 2:
                # Reduce all middle dims via any(); result [B, L]
                reduce_dims = tuple(range(1, tensor.dim() - 1))
                mask_2d = mask.any(dim=reduce_dims)
            else:
                mask_2d = mask  # [B, L]
            lens = mask_2d.sum(dim=-1)  # [B]
            key_valid_lens[key] = lens.tolist()
            if logger.isEnabledFor(logging.DEBUG):
                try:
                    logger.debug(
                        "GatherUnpad lens: key=%s batch=%d lens_sample=%s shape=%s",
                        key,
                        int(lens.numel()),
                        lens[:4].tolist() if lens.numel() > 0 else [],
                        tuple(tensor.shape),
                    )
                except Exception:
                    pass

        # 2) For each key, slice per-sample using its own lengths and repad to that key's max
        for key, tensor in list(batch.items()):
            if not isinstance(tensor, torch.Tensor) or tensor.dim() < 2:
                continue
            valid_lens_list = key_valid_lens.get(key)
            if not valid_lens_list:
                continue

            bsz = tensor.shape[0]
            last_dim = tensor.shape[-1]
            key_max_len = int(max(valid_lens_list) if len(valid_lens_list) > 0 else 0)
            if key_max_len == 0:
                continue

            # Choose pad value per key
            if key in ("input_ids", "responses", "prompts"):
                pad_value = pad_token_id
            elif key in ("attention_mask", "response_mask"):
                pad_value = 0
            elif key == "labels":
                pad_value = -100
            elif key == "position_ids":
                pad_value = 1
            else:
                pad_value = 0

            # Allocate new tensor for this key
            target_shape = list(tensor.shape)
            target_shape[-1] = key_max_len
            new_tensor = torch.full(target_shape, pad_value, dtype=tensor.dtype, device=tensor.device)

            # Copy per-sample slices
            for i in range(bsz):
                length_i = int(valid_lens_list[i]) if i < len(valid_lens_list) else last_dim
                length_i = max(0, min(length_i, last_dim))
                if length_i == 0:
                    continue
                if tensor.dim() == 2:
                    new_tensor[i, :length_i] = tensor[i, :length_i]
                elif tensor.dim() == 3:
                    new_tensor[i, :, :length_i] = tensor[i, :, :length_i]
                else:
                    slices_src = [slice(None)] * (tensor.dim() - 1) + [slice(0, length_i)]
                    slices_dst = [slice(None)] * (tensor.dim() - 1) + [slice(0, length_i)]
                    new_tensor[tuple([i if idx == 0 else s for idx, s in enumerate(slices_dst)])] = \
                        tensor[tuple([i if idx == 0 else s for idx, s in enumerate(slices_src)])]

            batch[key] = new_tensor
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "GatherUnpad repad: key=%s new_shape=%s pad_value=%s",
                    key,
                    tuple(new_tensor.shape),
                    str(pad_value),
                )

        # 4) Assert no -1 remains in critical keys
        for key in ("input_ids", "responses", "attention_mask", "response_mask", "position_ids"):
            t = batch.get(key)
            if isinstance(t, torch.Tensor):
                assert (t == -1).sum() == 0, f"Gather padding (-1) remains in key '{key}' after slicing"

    def _cache_step_record_slices(
        self,
        step_records_map: List[List[Dict[str, Any]]], # the container to store cached step_record
        valid_env_idx: List[int],
        vllm_batch: DataProto,
        action_batch_output: DataProto,
        env_outputs: Optional[List[Dict]] = None,  # For multi_modal_inputs (non-reconstruction mode)
        truncated_obs_messages: Optional[List[List[Dict]]] = None,  # For obs_messages (reconstruction mode)
    ) -> None:
        """Cache per-step rollout inputs and responses for stepwise logprob computation.

        Args:
            truncated_obs_messages: The TRUNCATED obs_messages used for tokenization.
                                   This is aligned with valid_env_idx, not env_outputs.
                                   Must match exactly what was tokenized to ensure reconstruction works.
        """

        if vllm_batch.batch is None or action_batch_output.batch is None:
            return

        # batch_tensors = vllm_batch.batch
        action_tensors = action_batch_output.batch
        multimodal_inputs = vllm_batch.non_tensor_batch.get("multi_modal_inputs") if vllm_batch.non_tensor_batch else None

        records_added = 0
        total_response_tokens = 0

        for local_idx, env_idx in enumerate(valid_env_idx):
            if env_idx >= len(step_records_map):
                continue

            record: Dict[str, Any] = {}

            # The tensors in action_batch_output are ALREADY STITCHED in vllm_rollout_spmd!
            # We just need to extract them and remove the right padding.

            # Get the already-stitched tensors from action_batch_output
            stitched_input_ids = action_tensors.get("input_ids")
            stitched_attention = action_tensors.get("attention_mask")
            stitched_position_ids = action_tensors.get("position_ids")
            responses_tensor = action_tensors["responses"]

            if stitched_input_ids is None or stitched_attention is None:
                continue

            # Extract tensors for this index
            stitched_input_ids = stitched_input_ids[local_idx].detach().cpu()
            stitched_attention = stitched_attention[local_idx].detach().cpu()
            responses_tensor = responses_tensor[local_idx].detach().cpu()

            # Get response_mask to identify actual vs padded tokens
            assert "response_mask" in action_tensors.keys(), "response_mask must be present in action_batch_output"
            response_mask = action_tensors["response_mask"][local_idx].detach().cpu()
            # Log mask details for only the first active sample per step
            if logger.isEnabledFor(logging.DEBUG) and local_idx == 0:
                pad_id = getattr(self.tokenizer, "pad_token_id", 0)
                eos_tok = action_batch_output.meta_info.get("eos_token_id") if action_batch_output.meta_info else None
                if eos_tok is None:
                    eos_tok = getattr(self.tokenizer, "eos_token_id", None)
                logger.debug(
                    "TrimDebug mask: local=%d env=%d mask_sum=%d mask_tail=%s pad_id=%s eos_id=%s",
                    local_idx,
                    env_idx,
                    int(response_mask.sum().item()),
                    response_mask[-10:].tolist(),
                    str(pad_id),
                    str(eos_tok),
                )
            response_length = int(response_mask.sum().item())
            if response_length <= 0:
                continue

            # Derive prompt length from action output for consistency
            # action attention_mask = [prompt_attn (left-padded)] + [response_mask (right-padded)]
            # So: prompt_length = sum(attention_mask) - sum(response_mask)
            action_attention = action_tensors.get("attention_mask")
            if action_attention is None:
                continue
            action_attention = action_attention[local_idx].detach().cpu()
            prompt_length = int(action_attention.sum().item()) - response_length

            # Total valid length (prompt + actual response, excluding right padding)
            total_valid_length = prompt_length + response_length

            # LEFT-TRIM: remove leading prompt left-padding BEFORE right-trim
            # Find first index where attention becomes 1 (start of real prompt token)
            nonzero_indices = (action_attention > 0).nonzero(as_tuple=False)
            start_idx = int(nonzero_indices[0].item()) if nonzero_indices.numel() > 0 else 0
            end_idx = start_idx + total_valid_length

            before_ids_len = int(stitched_input_ids.size(-1))
            # Apply left-trim + right-trim window to all stitched tensors
            stitched_input_ids = stitched_input_ids[..., start_idx:end_idx]
            stitched_attention = stitched_attention[..., start_idx:end_idx]

            if stitched_position_ids is not None:
                stitched_position_ids = stitched_position_ids[local_idx].detach().cpu()
                stitched_position_ids = stitched_position_ids[..., start_idx:end_idx]

            # Stitch responses and response_mask to match input_ids length
            # Responses mirror input_ids after trimming (prompt + actual response)
            stitched_responses = stitched_input_ids.clone()

            # response_mask should be left-padded with zeros for prompt portion
            # [0, 0, ..., 0 (prompt_length times), 1, 1, ..., 1 (response tokens)]
            prompt_mask_zeros = torch.zeros(prompt_length, dtype=response_mask.dtype)
            response_mask_trimmed = response_mask[..., :response_length]  # Remove right padding
            stitched_response_mask = torch.cat([prompt_mask_zeros, response_mask_trimmed], dim=-1)

            # Create labels: prompt portion gets -100 (ignored in loss), response portion gets actual tokens
            # This mimics how env_worker creates labels based on message role
            prompt_labels = torch.full((prompt_length,), -100, dtype=torch.long)
            # Response labels are the actual response tokens (trimmed to actual length)
            response_labels = responses_tensor[..., :response_length]
            stitched_labels = torch.cat([prompt_labels, response_labels], dim=-1)

            record_length = prompt_length + response_length
            record["prompt_length"] = prompt_length
            record["record_length"] = record_length
            record["input_ids"] = stitched_input_ids
            record["attention_mask"] = stitched_attention
            if stitched_labels is not None:
                record["labels"] = stitched_labels
            if stitched_position_ids is not None:
                record["position_ids"] = stitched_position_ids
            record["responses"] = stitched_responses  # Now same length as input_ids
            record["response_mask"] = stitched_response_mask  # Now same length as input_ids
            record["response_length"] = response_length
            total_response_tokens += response_length

            # Debug sanity check for alignment
            if stitched_labels.size(0) != stitched_input_ids.size(0):
                logger.warning(
                    "Stepwise cache length mismatch: input_ids=%d labels=%d prompt=%d resp=%d",
                    stitched_input_ids.size(0), stitched_labels.size(0), prompt_length, response_length,
                )
            # Enforce equality to catch issues early
            assert (
                stitched_labels.size(0) == stitched_input_ids.size(0)
            ), (
                f"Input/label length mismatch in stepwise cache: input_ids={stitched_input_ids.size(0)} "
                f"labels={stitched_labels.size(0)} prompt={prompt_length} resp={response_length}"
            )

            if multimodal_inputs is not None and local_idx < len(multimodal_inputs):
                mm_input = multimodal_inputs[local_idx]
                if isinstance(mm_input, dict):
                    record_mm = {}
                    for key, value in mm_input.items():
                        if isinstance(value, torch.Tensor):
                            record_mm[key] = value.detach().cpu()
                        else:
                            record_mm[key] = copy.deepcopy(value)
                    record["multi_modal_inputs"] = record_mm

            # Store obs_messages for reconstruction (use TRUNCATED version that matches input_ids)
            # Priority: Use truncated_obs_messages if available (reconstruction mode), else fallback to env_outputs
            if truncated_obs_messages is not None and local_idx < len(truncated_obs_messages):
                # Reconstruction mode: Store the EXACT messages used for tokenization (after truncation)
                # This ensures reconstruction generates the same input_ids and pixel_values
                record["obs_messages"] = copy.deepcopy(truncated_obs_messages[local_idx])
            elif env_outputs is not None and local_idx < len(env_outputs):
                # Fallback: Use original obs_messages from env_outputs (non-reconstruction mode)
                obs_messages = env_outputs[local_idx].get("obs_messages")
                if obs_messages is not None:
                    record["obs_messages"] = copy.deepcopy(obs_messages)

            step_records_map[env_idx].append(record)
            records_added += 1

            # Log only once per step (first active env) to reduce noise
            if logger.isEnabledFor(logging.DEBUG) and local_idx == 0:
                mask_tokens = int(response_mask.sum().item())
                logger.debug(
                    "Critic stepwise cache env=%d step=%d record_length=%d response_tokens=%d mask_tokens=%d",
                    env_idx,
                    len(step_records_map[env_idx]),
                    record_length,
                    record["response_length"],
                    mask_tokens,
                )

        if records_added and logger.isEnabledFor(logging.INFO):
            logger.info(
                "Critic stepwise cache appended %d records (%d tokens) across %d envs",
                records_added,
                total_response_tokens,
                len(valid_env_idx),
            )

    def _truncate_to_last_n_images(self, messages: List[Dict], max_images: int) -> List[Dict]:
        """
        Apply sliding window to images while preserving all text messages.
        
        Behavior (matching UITARSAgent):
        - Keep ALL text messages (system, user text, assistant responses)
        - Only apply sliding window to image content
        - Keep last N images based on max_images parameter
        
        Args:
            messages: Full message history from EnvWorker
            max_images: Maximum number of images to keep (0 = no truncation)
            
        Returns:
            Message list with image truncation applied
        """
        if max_images <= 0:
            return messages
            
        # Count and track images across all messages
        image_messages = []
        for i, msg in enumerate(messages):
            if msg.get("content"):
                for j, content_item in enumerate(msg["content"]):
                    if content_item.get("type") == "image":
                        image_messages.append((i, j))  # Track message index and content index
        
        # If within limit, return as-is
        if len(image_messages) <= max_images:
            return messages
            
        # Deep copy messages to avoid modifying original
        import copy
        result_messages = copy.deepcopy(messages)
        
        # Determine which images to keep (last N)
        images_to_keep = image_messages[-max_images:]
        images_to_keep_set = set(images_to_keep)
        
        # Remove images that are not in the keep set
        for msg_idx, content_idx in image_messages:
            if (msg_idx, content_idx) not in images_to_keep_set:
                # Find and remove this specific image content
                # Note: We need to be careful about modifying indices
                msg = result_messages[msg_idx]
                if msg.get("content"):
                    # Filter out this specific image
                    new_content = []
                    for j, content_item in enumerate(msg["content"]):
                        if j == content_idx and content_item.get("type") == "image":
                            # Skip this image
                            continue
                        new_content.append(content_item)
                    
                    # Update message content
                    if new_content:
                        msg["content"] = new_content
                    else:
                        # If no content left, mark for removal
                        msg["_remove"] = True
        
        # Remove messages that have no content left (marked for removal)
        result_messages = [msg for msg in result_messages if not msg.get("_remove", False)]
        
        return result_messages
    
    def _prepare_vllm_inputs(self, env_outputs: List[Dict]) -> Tuple[Optional[DataProto], List[int], List[List[Dict]]]:
        """Prepare vLLM inputs from environment outputs.

        Returns:
            Tuple of (batch, valid_env_idx, truncated_obs_messages)
            - truncated_obs_messages is the EXACT messages used for tokenization (after image truncation)
        """
        valid_obs_messages = [
            x["obs_messages"] for x in env_outputs
            if x["obs_messages"] is not None
        ]
        valid_env_idx = [
            x["env_idx"] for x in env_outputs
            if x["obs_messages"] is not None
        ]

        if not valid_obs_messages:
            return None, [], []
        
        # Apply sliding window truncation if configured
        max_history_images = getattr(self.config.worker.rollout, 'max_history_images', 0)
        if max_history_images > 0:
            truncated_messages = []
            for i, messages in enumerate(valid_obs_messages):
                truncated = self._truncate_to_last_n_images(messages, max_history_images)
                truncated_messages.append(truncated)
                
                # Count and log truncation info for debugging
                original_images = sum(1 for msg in messages if msg.get("content") and any(
                    content.get("type") == "image" 
                    for content in msg.get("content", [])
                    if isinstance(content, dict)
                ))
                truncated_images = sum(1 for msg in truncated if msg.get("content") and any(
                    content.get("type") == "image" 
                    for content in msg.get("content", [])
                    if isinstance(content, dict)
                ))
                
                # Assert that truncation worked correctly
                assert truncated_images <= max_history_images, \
                    f"Env {valid_env_idx[i]}: After truncation, still have {truncated_images} images " \
                    f"(max_history_images={max_history_images}). Original had {original_images} images."
                
                # Mute truncation detail in debug mode to reduce noise
                if original_images != truncated_images and not getattr(self.config.task_manager, 'debug', False):
                    logger.debug(
                        f"Env {valid_env_idx[i]}: Truncated images from {original_images} to {truncated_images} "
                        f"(max_history_images={max_history_images})"
                    )
            
            valid_obs_messages = truncated_messages
        
        # For stepwise mode, we need full tokenization to cache proper input_ids
        # fast_rollout=True skips tokenization and returns empty tensors
        use_fast_rollout = not self.config.worker.actor.use_stepwise_logprob
        dataset = OSWorldDataset(
            valid_obs_messages,
            tokenizer=self.tokenizer,
            processor=self.processor,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation="right",
            format_prompt=self.config.data.format_prompt,
            max_pixels=self.config.data.max_pixels,
            min_pixels=self.config.data.min_pixels,
            fast_rollout=use_fast_rollout,
            enable_dynamic_padding=self.config.worker.rollout.enable_dynamic_padding,
        )
        
        # Determine optimal worker count for tokenization
        # HuggingFace processor uses ~16 internal threads per call (torch/numpy/C++)
        # Optimal workers ≈ CPU cores / internal threads to avoid thread explosion
        # Testing on 96-core machine: 6 workers optimal (96/16=6), 7+ causes contention
        num_samples = len(dataset)
        cpu_count = os.cpu_count() or 16
        optimal_workers = max(1, cpu_count // 16)
        num_workers = min(optimal_workers, num_samples)

        def get_dataset_item(index):
            return dataset[index]

        tok_start = time.time()
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            batch_dict = list(executor.map(get_dataset_item, range(len(dataset))))
        tok_time = (time.time() - tok_start) * 1000

        collate_start = time.time()
        batch_dict = collate_fn_dataproto(
            batch_dict,
            enable_dynamic_padding=self.config.worker.rollout.enable_dynamic_padding,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        batch = DataProto.from_single_dict(batch_dict)
        collate_time = (time.time() - collate_start) * 1000

        logger.info(
            f"Full tokenization: {num_samples} samples, {num_workers} workers, "
            f"tok={tok_time:.1f}ms, collate={collate_time:.1f}ms"
        )

        # Add stepwise flag to meta_info if stepwise mode is enabled
        if self.config.worker.actor.use_stepwise_logprob:
            batch.meta_info = batch.meta_info or {}
            batch.meta_info["enable_stepwise"] = True

        # Return the truncated messages (after max_history_images filtering)
        # These are the EXACT messages that were tokenized
        return batch, valid_env_idx, valid_obs_messages

    def _prepare_vllm_inputs_minimal(self, env_outputs: List[Dict]) -> Tuple[Optional[DataProto], List[int], List[List[Dict]]]:
        """
        Lightweight vLLM input preparation - only what vLLM actually needs.

        This is the FAST PATH (~10ms) that runs in the main thread for async dual-pipeline.

        vLLM only needs:
        - raw_prompt_ids: Light text tokenization
        - multi_modal_data: PIL images (already available from env_worker)

        Does NOT compute:
        - input_ids, attention_mask, position_ids (full processor() call)
        - These are computed async in background for step record caching

        Args:
            env_outputs: List of environment outputs with obs_messages

        Returns:
            Tuple of (DataProto with minimal vLLM inputs, valid_env_idx, truncated_messages)
            truncated_messages: The actual messages used for vLLM (after truncation)
        """
        from qwen_vl_utils import process_vision_info

        # Extract valid obs_messages
        valid_obs_messages = [
            x["obs_messages"] for x in env_outputs if x["obs_messages"] is not None
        ]
        valid_env_idx = [
            x["env_idx"] for x in env_outputs if x["obs_messages"] is not None
        ]

        if not valid_obs_messages:
            return None, [], []

        # Apply sliding window truncation if configured (same as full path)
        max_history_images = getattr(self.config.worker.rollout, 'max_history_images', 0)
        if max_history_images > 0:
            truncated_messages = []
            for messages in valid_obs_messages:
                truncated = self._truncate_to_last_n_images(messages, max_history_images)
                truncated_messages.append(truncated)
            valid_obs_messages = truncated_messages

        # CRITICAL: Deepcopy for async processing to prevent race conditions
        # When async step record processing is enabled, background thread does full tokenization
        # while main thread continues with env.step(), so we need a consistent snapshot.
        # Note: _truncate_to_last_n_images may return original reference if no truncation needed
        enable_async = getattr(self.config.worker.rollout, 'enable_async_step_records', True)

        # Performance timing for diagnostics
        _t_start = time.time()
        _t_deepcopy = 0
        _t_parallel = 0

        if enable_async:
            # Optimized shallow copy: copy message structure but share PIL image references
            # PIL images are immutable during vLLM processing, so sharing is safe
            # This avoids expensive deepcopy of ~4GB+ of image data
            _t_dc_start = time.time()

            def shallow_copy_messages(msgs):
                """Shallow copy message structure, share image references."""
                copied = []
                for msg in msgs:
                    msg_copy = {"role": msg["role"]}
                    if isinstance(msg.get("content"), list):
                        # Copy content list but share image objects
                        msg_copy["content"] = [
                            item.copy() if isinstance(item, dict) else item
                            for item in msg["content"]
                        ]
                    else:
                        msg_copy["content"] = msg.get("content")
                    copied.append(msg_copy)
                return copied

            valid_obs_messages = [shallow_copy_messages(msgs) for msgs in valid_obs_messages]
            _t_deepcopy = time.time() - _t_dc_start

        # Parallelized construction using ThreadPoolExecutor (vs sequential loop)
        # This parallelizes: apply_chat_template + tokenizer.encode + process_vision_info
        # across all samples, reducing ~20s to ~2-3s for 367 samples
        _t_parallel_start = time.time()

        def process_single_message(messages):
            """Process a single message for vLLM input preparation."""
            # Light text tokenization only (~10-20ms per sample)
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            raw_prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

            # Extract PIL images (no processing, ~1-5ms per sample)
            image_inputs, _, _ = process_vision_info(messages, return_video_kwargs=True)
            multi_modal_data = {"image": image_inputs} if image_inputs else {}

            return raw_prompt_ids, multi_modal_data

        # Use ThreadPoolExecutor for parallelization (64 workers like sync path)
        with ThreadPoolExecutor(max_workers=64) as executor:
            results = list(executor.map(process_single_message, valid_obs_messages))

        _t_parallel = time.time() - _t_parallel_start

        # Unpack results
        if results:
            raw_prompt_ids_list, multi_modal_data_list = zip(*results)
            raw_prompt_ids_list = list(raw_prompt_ids_list)
            multi_modal_data_list = list(multi_modal_data_list)
        else:
            raw_prompt_ids_list = []
            multi_modal_data_list = []

        # Log timing diagnostics (only at DEBUG level to avoid spam)
        _total_time = time.time() - _t_start
        if _total_time > 1.0:  # Only log if preparation takes > 1s
            logger.info(f"⏱️ _prepare_vllm_inputs_minimal timing: "
                       f"shallow_copy={_t_deepcopy*1000:.1f}ms, "
                       f"parallel_process={_t_parallel*1000:.1f}ms, "
                       f"total={_total_time*1000:.1f}ms for {len(valid_obs_messages)} samples")

        # Create minimal DataProto
        # vLLM extracts raw_prompt_ids and multi_modal_data from non_tensor_batch
        # Tensor batch fields are dummy placeholders (not used by vLLM!)
        batch_dict = {
            # Dummy tensors (required by DataProto structure but NOT used by vLLM)
            "input_ids": torch.zeros((len(valid_obs_messages), 0), dtype=torch.long),
            "attention_mask": torch.zeros((len(valid_obs_messages), 0), dtype=torch.long),
            "position_ids": torch.zeros((len(valid_obs_messages), 3, 0), dtype=torch.long),

            # Actual vLLM inputs (in non_tensor_batch)
            "raw_prompt_ids": np.array(raw_prompt_ids_list, dtype=object),
            "multi_modal_data": np.array(multi_modal_data_list, dtype=object),
        }

        batch = DataProto.from_single_dict(batch_dict)

        # Add stepwise flag to meta_info if stepwise mode is enabled
        if self.config.worker.actor.use_stepwise_logprob:
            batch.meta_info = batch.meta_info or {}
            batch.meta_info["enable_stepwise"] = True

        logger.debug(f"Prepared minimal vLLM inputs for {len(valid_obs_messages)} environments (fast path)")

        # Return truncated messages so background thread uses same data as vLLM
        return batch, valid_env_idx, valid_obs_messages

    def _collect_results(
        self,
        cur_env_workers,
        env_outputs,
        eval_results_objects,
        perf_enabled,
        skip_train_dict=False
    ):
        """Collect training data and/or evaluation results.

        Args:
            skip_train_dict: If True, skip collecting train_dict (for stepwise mode).
                            Only collect evaluation results.
        """
        process_results = None
        first_worker_metrics = None

        # Only collect training dictionaries if not skipping
        if not skip_train_dict:
            with performance_context(
                "post_processing.data_construction.train_dict_parallel",
                "post_processing",
                enabled=perf_enabled
            ):
                if perf_enabled and cur_env_workers:
                    # Get detailed metrics from first worker
                    first_worker_result = ray.get(
                        cur_env_workers[0].get_train_dict_with_metrics.remote()
                    )
                    other_workers_results = ray.get([
                        w.get_train_dict.remote()
                        for w in cur_env_workers[1:]
                    ])

                    process_results = [first_worker_result["train_dict"]] + other_workers_results
                    first_worker_metrics = first_worker_result.get("performance_metrics")
                else:
                    process_results = ray.get([
                        w.get_train_dict.remote()
                        for w in cur_env_workers
                    ])
                    first_worker_metrics = None
        else:
            logger.info("Stepwise mode: Skipping get_train_dict() - data already in step_records")
        
        # Collect evaluation results
        with performance_context(
            "task_evaluation.evaluation.evaluation_execution",
            "task_evaluation",
            enabled=perf_enabled
        ):
            # Ensure all environments have triggered evaluation
            for i, out in enumerate(env_outputs):
                if out.get("is_done") and eval_results_objects[i] is None:
                    eval_results_objects[i] = cur_env_workers[i].evaluate.remote()
            
            # Wait for all evaluation results with exception handling and timeout
            eval_results_with_metrics = []
            eval_timeout = 120  # 120 seconds timeout for ray.get
            for i, future in enumerate(eval_results_objects):
                try:
                    if future is not None:
                        result = ray.get(future, timeout=eval_timeout)
                        eval_results_with_metrics.append(result)
                    else:
                        logger.warning(f"Rollout {i} has no evaluation future, using default 0.0")
                        eval_results_with_metrics.append(0.0)
                except ray.exceptions.GetTimeoutError:
                    logger.warning(f"Rollout {i} evaluation timed out after {eval_timeout}s, using default 0.0")
                    eval_results_with_metrics.append(0.0)
                except Exception as e:
                    logger.warning(f"Rollout {i} evaluation failed: {e}, using default 0.0")
                    eval_results_with_metrics.append(0.0)
        
        # Process evaluation results
        eval_results = []
        for result_data in eval_results_with_metrics:
            if isinstance(result_data, dict):
                eval_results.append(result_data.get("eval_result", 0.0))
            elif hasattr(result_data, "__iter__") and not isinstance(result_data, str):
                eval_results.append(float(result_data) if result_data is not None else 0.0)
            else:
                eval_results.append(float(result_data) if result_data is not None else 0.0)
        
        return process_results, eval_results

    def _organize_stepwise_batch(
        self,
        step_records_map: List[List[Dict]],
        eval_results: List[float],
        format_rewards: List[float],
        expanded_task_configs: List[Dict]
    ) -> DataProto:
        """Organize step records into efficient nested list structure WITHOUT padding.

        The step_records_map already contains properly structured tensors.
        We just need to reorganize them into the DataProto format.

        Args:
            step_records_map: List[List[Dict]] where each Dict contains tensor fields
            eval_results: Evaluation results for each trajectory
            format_rewards: Format rewards for each trajectory
            expanded_task_configs: Task configurations

        Returns:
            DataProto with efficient nested list structure
        """
        batch_size = len(step_records_map)

        # === Trace Filtering (for use_obs_messages_reconstruction=True) ===
        # Filter out traces with invalid responses and replace with valid ones from the SAME task_id group
        # Groups with >2 invalid traces are marked as invalid_group for downstream filtering
        num_content_filtered_traces = 0
        invalid_group_task_ids = []
        if self.config.worker.rollout.use_obs_messages_reconstruction:
            step_records_map, eval_results, format_rewards, num_content_filtered_traces, invalid_group_task_ids = self._filter_and_replace_traces(
                step_records_map, eval_results, format_rewards, expanded_task_configs
            )

        # Directly extract the nested structure - step_records_map already has tensors!
        # Transform from List[List[Dict[field->tensor]]] to Dict[field->List[List[tensor]]]
        input_ids_nested = [[record.get("input_ids", torch.zeros(0, dtype=torch.long))
                             for record in traj] for traj in step_records_map]
        attention_mask_nested = [[record.get("attention_mask", torch.zeros(0, dtype=torch.float32))
                                  for record in traj] for traj in step_records_map]
        labels_nested = [[record.get("labels", torch.zeros(0, dtype=torch.long))
                          for record in traj] for traj in step_records_map]
        position_ids_nested = [[record.get("position_ids", torch.zeros(0, dtype=torch.long))
                                for record in traj] for traj in step_records_map]
        responses_nested = [[record.get("responses", torch.zeros(0, dtype=torch.long))
                            for record in traj] for traj in step_records_map]
        response_mask_nested = [[record.get("response_mask", torch.zeros(0, dtype=torch.float32))
                                 for record in traj] for traj in step_records_map]

        # Conditional extraction based on storage strategy
        if self.config.worker.rollout.use_obs_messages_reconstruction:
            # NEW PATH: Extract obs_messages for trainer reconstruction
            obs_messages_nested = [[record.get("obs_messages", [])
                                    for record in traj] for traj in step_records_map]
            multi_modal_nested = None  # Not used in new path
        else:
            # OLD PATH: Extract preprocessed pixel_values
            multi_modal_nested = [[record.get("multi_modal_inputs", {})
                                   for record in traj] for traj in step_records_map]
            obs_messages_nested = None  # Not used in old path

        # Calculate rewards (combining eval_results and format_rewards)
        rewards = torch.tensor(
            [float(e) + 0.5 * float(f) for e, f in zip(eval_results, format_rewards)],
            dtype=torch.float32
        )

        # Create tensors dict for DataProto.from_dict
        tensors = {
            # Flat tensors that are already batch-level aggregated
            "eval_results": torch.tensor(eval_results, dtype=torch.float32),
            "format_rewards": torch.tensor(format_rewards, dtype=torch.float32),
            "rewards": rewards,
            # Note: token_level_scores will be computed during forward pass
            # by broadcasting rewards to match the total sequence length
        }

        # Create non-tensors dict with numpy arrays of nested lists
        # Important: For ragged nested lists with multi-dimensional tensors (e.g., MRoPE position_ids [3, seq_len]),
        # we must pre-allocate empty object arrays and assign elements individually to prevent numpy from
        # attempting automatic broadcasting which fails on irregular shapes.

        # Helper function to create object array from nested list safely
        def create_object_array_from_nested(nested_list):
            """Create numpy object array from nested list without triggering broadcasting."""
            arr = np.empty(len(nested_list), dtype=object)
            for i, item in enumerate(nested_list):
                arr[i] = item
            return arr

        # Build non_tensors dict with conditional multi_modal strategy
        non_tensors = {
            # Core tensors as nested lists - actual lengths preserved!
            # Each element is List[Tensor] where tensors can be multi-dimensional (e.g., position_ids: [3, seq_len])
            "input_ids": create_object_array_from_nested(input_ids_nested),           # List[List[Tensor]]
            "attention_mask": create_object_array_from_nested(attention_mask_nested),  # List[List[Tensor]]
            "labels": create_object_array_from_nested(labels_nested),                  # List[List[Tensor]]
            "position_ids": create_object_array_from_nested(position_ids_nested),      # List[List[Tensor]]
            "responses": create_object_array_from_nested(responses_nested),            # List[List[Tensor]]
            "response_mask": create_object_array_from_nested(response_mask_nested),    # List[List[Tensor]]

            # Metadata
            "uid": np.array([x["id"] for x in expanded_task_configs], dtype=object),
            "task_id": np.array([x["id"] for x in expanded_task_configs], dtype=object),
            "_sample_index": np.arange(batch_size, dtype=np.int64),
        }

        # Storage strategy: use separate keys for different paths
        if self.config.worker.rollout.use_obs_messages_reconstruction:
            # NEW PATH: Store obs_messages in separate "obs_messages" key (reconstructed in actor)
            non_tensors["obs_messages"] = create_object_array_from_nested(obs_messages_nested)  # List[List[Dict]] - obs_messages
            # Do NOT create multi_modal_inputs key in this path
        else:
            # OLD PATH: Store preprocessed pixel_values in multi_modal_inputs key (backward compatible)
            non_tensors["multi_modal_inputs"] = create_object_array_from_nested(multi_modal_nested)  # List[List[Dict]] - pixel_values
            # Do NOT create obs_messages key in this path

        # Create meta_info
        meta_info = {
            "use_stepwise_logprob": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "temperature": self.config.worker.rollout.temperature,
            "num_content_filtered_traces": num_content_filtered_traces,
            # Task groups with >2 invalid traces - to be filtered in train_manager
            # Stored in meta_info (not non_tensor_batch) as it's batch-level metadata
            "invalid_group_task_ids": invalid_group_task_ids,
            # No max_record_len or response_lengths needed - dynamic padding!
        }

        # Create DataProto using from_dict which properly handles batch_size
        batch = DataProto.from_dict(
            tensors=tensors,
            non_tensors=non_tensors,
            meta_info=meta_info
        )

        logger.info(
            f"Organized stepwise batch: batch_size={batch_size}, "
            f"rewards={rewards.tolist()}, no global padding applied"
        )

        return batch

    # ==================== Trace Filtering Methods ====================

    def _filter_and_replace_traces(
        self,
        step_records_map: List[List[Dict]],
        eval_results: List[float],
        format_rewards: List[float],
        expanded_task_configs: List[Dict],
    ) -> Tuple[List[List[Dict]], List[float], List[float], int, List[str]]:
        """
        Filter traces with invalid responses and replace with valid ones from the SAME task_id group.

        Invalid trace = ANY step has:
        - Language other than Chinese/English
        - Too many foreign (non-CN/EN) characters
        - Emoji characters

        Note: Multi-newlines and repetitive patterns are handled via format_reward=-0.5
        in _execute_rollout_steps, not filtered here.

        IMPORTANT: Replacement is task_id-aware. Invalid traces are only replaced with
        valid traces from the same task_id group to preserve GRPO group-relative reward semantics.

        If a task_id group has MORE THAN 2 invalid traces, the entire group is marked as
        "invalid_group" and returned for downstream filtering in train_manager.py.

        Args:
            step_records_map: List of trajectories, each trajectory is a list of step records
            eval_results: Evaluation results for each trajectory
            format_rewards: Format rewards for each trajectory
            expanded_task_configs: Task configurations (expanded by rollout_n)

        Returns:
            Tuple of (step_records_map, eval_results, format_rewards, num_invalid_traces, invalid_group_task_ids)
            - invalid_group_task_ids: List of task_ids where the group has >2 invalid traces
        """
        import random
        import copy
        from collections import defaultdict

        batch_size = len(step_records_map)
        valid_indices = []
        invalid_indices = []
        rejection_reasons = {}
        rejected_responses = {}

        # Phase 1: Check validity of all traces
        for trace_idx in range(batch_size):
            is_valid, reason, response_preview = self._check_trace_validity(step_records_map[trace_idx])
            if is_valid:
                valid_indices.append(trace_idx)
            else:
                invalid_indices.append(trace_idx)
                rejection_reasons[trace_idx] = reason
                rejected_responses[trace_idx] = response_preview

        logger.info(f"[TraceFilter] Batch: {batch_size}, valid: {len(valid_indices)}, invalid: {len(invalid_indices)}")

        # Log rejected responses for debugging (first 5)
        if invalid_indices:
            for idx in invalid_indices[:5]:
                logger.warning(f"[TraceFilter] Trace {idx} rejected: {rejection_reasons[idx]}")
                logger.warning(f"[TraceFilter] Response: {rejected_responses[idx]}")

        # Phase 2: Count invalid traces per task_id to identify groups with >2 invalid
        task_id_to_invalid_count = defaultdict(int)
        for invalid_idx in invalid_indices:
            task_id = expanded_task_configs[invalid_idx].get("id", "unknown")
            task_id_to_invalid_count[task_id] += 1

        # Groups with >2 invalid traces are marked as invalid_group
        invalid_group_task_ids = [
            task_id for task_id, count in task_id_to_invalid_count.items()
            if count > 2
        ]

        if invalid_group_task_ids:
            logger.warning(f"[TraceFilter] {len(invalid_group_task_ids)} task groups have >2 invalid traces (will be filtered): {invalid_group_task_ids[:5]}{'...' if len(invalid_group_task_ids) > 5 else ''}")

        # Phase 3: If no valid traces, keep original
        if len(valid_indices) == 0:
            logger.warning("[TraceFilter] ALL traces failed filter! Keeping original.")
            all_task_ids = list(set(cfg.get("id", "unknown") for cfg in expanded_task_configs))
            return step_records_map, eval_results, format_rewards, len(invalid_indices), all_task_ids

        # Phase 4: No invalid traces, return as-is
        if len(invalid_indices) == 0:
            return step_records_map, eval_results, format_rewards, 0, []

        # Convert to mutable lists if needed
        eval_results = list(eval_results)
        format_rewards = list(format_rewards)

        # Phase 5: Build task_id -> valid_indices mapping for task-aware replacement
        task_id_to_valid_indices = defaultdict(list)
        for valid_idx in valid_indices:
            task_id = expanded_task_configs[valid_idx].get("id", "unknown")
            task_id_to_valid_indices[task_id].append(valid_idx)

        # Phase 6: Replace invalid traces with valid ones from the SAME task_id group
        # Skip replacement for groups that are already marked as invalid_group (>2 invalid)
        replaced_count = 0
        skipped_count = 0
        invalid_group_set = set(invalid_group_task_ids)

        for invalid_idx in invalid_indices:
            task_id = expanded_task_configs[invalid_idx].get("id", "unknown")

            # Skip replacement for invalid groups - they will be filtered in train_manager
            if task_id in invalid_group_set:
                logger.debug(f"[TraceFilter] Trace {invalid_idx} skipped (task_id={task_id} is invalid_group)")
                skipped_count += 1
                continue

            same_task_valid_indices = task_id_to_valid_indices.get(task_id, [])

            if same_task_valid_indices:
                # Replace with a random valid trace from the same task_id group
                valid_idx = random.choice(same_task_valid_indices)

                # Deep copy the valid trace data
                step_records_map[invalid_idx] = copy.deepcopy(step_records_map[valid_idx])
                eval_results[invalid_idx] = eval_results[valid_idx]
                format_rewards[invalid_idx] = format_rewards[valid_idx]

                logger.info(f"[TraceFilter] Trace {invalid_idx} ({rejection_reasons[invalid_idx]}) -> replaced with {valid_idx} (same task_id={task_id})")
                replaced_count += 1
            else:
                # No valid trace in the same task_id group - should not happen if count <= 2
                # but handle gracefully
                logger.warning(f"[TraceFilter] Trace {invalid_idx} ({rejection_reasons[invalid_idx]}) -> SKIPPED (no valid trace for task_id={task_id})")
                skipped_count += 1

        logger.info(f"[TraceFilter] Replaced {replaced_count}/{batch_size} traces, skipped {skipped_count}")
        return step_records_map, eval_results, format_rewards, len(invalid_indices), invalid_group_task_ids

    def _check_trace_validity(self, step_records: List[Dict]) -> Tuple[bool, str, str]:
        """
        Check if all steps in a trace pass validity filters.

        Args:
            step_records: List of step record dicts containing 'responses' tensor

        Returns:
            Tuple of (is_valid, rejection_reason, response_preview)
        """
        for step_idx, record in enumerate(step_records):
            response_tensor = record.get("responses")
            if response_tensor is None:
                continue

            # Extract only actual response tokens using response_mask
            # Note: responses field is a clone of input_ids (prompt + response),
            # so we must use response_mask to filter to just the response portion
            response_mask = record.get("response_mask")
            if response_mask is not None:
                # response_mask: [0, 0, ..., 0 (prompt), 1, 1, ..., 1 (response)]
                response_indices = response_mask.bool()
                actual_response = response_tensor[response_indices]
                response_text = self.tokenizer.decode(actual_response.tolist(), skip_special_tokens=True)
            else:
                # Fallback: decode entire tensor (shouldn't happen in normal flow)
                response_text = self.tokenizer.decode(response_tensor.tolist(), skip_special_tokens=True)

            # Check 1: Language detection (skip short text)
            if len(response_text) >= 10:
                lang = self._detect_language(response_text)
                if lang not in ["zh", "en", "unknown"]:
                    highlighted = self._highlight_foreign_chars(response_text)
                    return False, f"step_{step_idx}: lang={lang}", highlighted

            # Check 2: Absolute count of non-CN/EN characters (catches scattered garbage)
            foreign_count = self._count_foreign_chars(response_text)
            if foreign_count > 10:
                highlighted = self._highlight_foreign_chars(response_text)
                return False, f"step_{step_idx}: foreign_chars={foreign_count}", highlighted

            # Check 3: Emoji detection
            if self._contains_emoji(response_text):
                highlighted = self._highlight_emojis(response_text)
                return False, f"step_{step_idx}: contains_emoji", highlighted

        return True, "", ""

    def _has_repetitive_pattern(self, text: str, min_len: int = 2, max_len: int = 20, threshold: int = 5) -> bool:
        """
        Detect highly repetitive consecutive substrings.

        Examples that return True:
        - "то то то то то то то то то то то то то то" (same word repeated)
        - "เหน.เหน.เหน.เหน.เหน.เหน.เหน.เหน.เหน." (same phrase repeated)

        Args:
            text: Input text to check
            min_len: Minimum substring length to check
            max_len: Maximum substring length to check
            threshold: Number of consecutive repeats that triggers detection

        Returns:
            True if repetitive pattern found
        """
        if len(text) < min_len * threshold:
            return False

        # Check for consecutive repetitions of substrings
        for length in range(min_len, min(max_len + 1, len(text) // threshold + 1)):
            i = 0
            while i <= len(text) - length * threshold:
                substring = text[i:i + length]

                # Skip if substring is all whitespace
                if not substring.strip():
                    i += 1
                    continue

                # Count consecutive occurrences
                count = 1
                pos = i + length
                while pos + length <= len(text) and text[pos:pos + length] == substring:
                    count += 1
                    pos += length

                if count >= threshold:
                    return True

                i += 1

        return False

    def _detect_language(self, text: str) -> str:
        """
        Detect language using fast-langdetect with Unicode fallback.

        Returns: 'zh', 'en', 'unknown', or other ISO 639-1 codes
        """
        try:
            result = detect(text, low_memory=False)
            return result.get('lang', 'unknown').lower()
        except ImportError:
            # Fallback: Unicode range detection
            return self._detect_language_by_unicode(text)
        except Exception:
            return "unknown"

    def _detect_language_by_unicode(self, text: str) -> str:
        """
        Fallback language detection using Unicode character ranges.

        Unicode ranges:
        - CJK Unified Ideographs: U+4E00 to U+9FFF (Chinese)
        - Basic Latin: U+0000 to U+007F (English/ASCII)
        """
        cjk_count = 0
        latin_count = 0
        other_count = 0

        for char in text:
            code = ord(char)
            # CJK Unified Ideographs
            if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
                cjk_count += 1
            # Basic Latin + Latin Extended
            elif code <= 0x007F or (0x0080 <= code <= 0x00FF):
                latin_count += 1
            elif char.isalpha():
                other_count += 1

        total = cjk_count + latin_count + other_count
        if total == 0:
            return "unknown"

        if cjk_count / total > 0.3:
            return "zh"
        elif latin_count / total > 0.5:
            return "en"
        elif other_count / total > 0.3:
            return "other"  # Non-CN/EN language detected
        return "unknown"

    def _count_foreign_chars(self, text: str) -> int:
        """
        Count characters that are not Chinese or English/Latin.

        This catches scattered garbage characters even when they don't
        dominate the text (e.g., mixed Russian/Korean/Thai in English text).

        Args:
            text: Input text to analyze

        Returns:
            Count of non-CN/EN alphabetic characters
        """
        count = 0
        for char in text:
            code = ord(char)
            # Skip CJK characters (Chinese)
            if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
                continue
            # Skip Basic Latin and Latin Extended (English)
            if code <= 0x007F or (0x0080 <= code <= 0x00FF):
                continue
            # Count other alphabetic characters (Russian, Korean, Thai, Arabic, etc.)
            # Note: Numbers and symbols are NOT counted (char.isalpha() excludes them)
            if char.isalpha():
                count += 1
        return count

    def _contains_emoji(self, text: str) -> bool:
        """
        Check if text contains any emoji characters.

        Emoji Unicode ranges:
        - U+1F600-U+1F64F: Emoticons
        - U+1F300-U+1F5FF: Misc Symbols and Pictographs
        - U+1F680-U+1F6FF: Transport and Map
        - U+1F1E0-U+1F1FF: Flags
        - U+2600-U+26FF: Misc symbols
        - U+2700-U+27BF: Dingbats
        - U+1F900-U+1F9FF: Supplemental Symbols and Pictographs
        - U+1FA00-U+1FAFF: Symbols and Pictographs Extended-A

        Args:
            text: Input text to check

        Returns:
            True if any emoji is found
        """
        for char in text:
            code = ord(char)
            # Common emoji ranges
            if (0x1F600 <= code <= 0x1F64F or  # Emoticons
                0x1F300 <= code <= 0x1F5FF or  # Misc Symbols and Pictographs
                0x1F680 <= code <= 0x1F6FF or  # Transport and Map
                0x1F1E0 <= code <= 0x1F1FF or  # Flags
                0x2600 <= code <= 0x26FF or    # Misc symbols
                0x2700 <= code <= 0x27BF or    # Dingbats
                0x1F900 <= code <= 0x1F9FF or  # Supplemental Symbols
                0x1FA00 <= code <= 0x1FAFF):   # Extended-A
                return True
        return False

    def _highlight_foreign_chars(self, text: str) -> str:
        """Highlight foreign (non-CN/EN) characters with >>> markers."""
        result = []
        for char in text:
            code = ord(char)
            # Check if foreign character
            is_cjk = 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            is_latin = code <= 0x007F or (0x0080 <= code <= 0x00FF)
            if not is_cjk and not is_latin and char.isalpha():
                result.append(f">>>{char}<<<")
            else:
                result.append(char)
        return "".join(result)

    def _highlight_emojis(self, text: str) -> str:
        """Highlight emoji characters with >>> markers."""
        result = []
        for char in text:
            code = ord(char)
            if (0x1F600 <= code <= 0x1F64F or
                0x1F300 <= code <= 0x1F5FF or
                0x1F680 <= code <= 0x1F6FF or
                0x1F1E0 <= code <= 0x1F1FF or
                0x2600 <= code <= 0x26FF or
                0x2700 <= code <= 0x27BF or
                0x1F900 <= code <= 0x1F9FF or
                0x1FA00 <= code <= 0x1FAFF):
                result.append(f">>>{char}<<<")
            else:
                result.append(char)
        return "".join(result)

    # ==================== End Trace Filtering Methods ====================

    def _build_batch(
        self,
        process_results,
        eval_results,
        format_rewards,
        expanded_task_configs
    ) -> DataProto:
        """Build final DataProto batch from rollout results."""
        # Legacy 2D batch building
        base_dict = collate_fn_dataproto(
            process_results,
            enable_dynamic_padding=self.config.worker.rollout.enable_dynamic_padding,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        batch = DataProto.from_single_dict(base_dict)

        # Add rollout-specific fields
        batch.batch["eval_results"] = torch.tensor(
            [float(x) for x in eval_results],
            dtype=torch.float32
        )
        batch.batch["format_rewards"] = torch.tensor(format_rewards, dtype=torch.float32)
        batch.non_tensor_batch["uid"] = np.array(
            [x["id"] for x in expanded_task_configs],
            dtype=object
        )
        batch.non_tensor_batch["task_id"] = np.array(
            [x["id"] for x in expanded_task_configs],
            dtype=object
        )
        batch.non_tensor_batch["_sample_index"] = np.arange(len(batch), dtype=np.int64)

        # Aggregate final rewards
        batch.batch["rewards"] = (
            batch.batch["eval_results"] + 0.5 * batch.batch["format_rewards"]
        )
        
        # Broadcast scalar reward to each token
        seq_len = batch.batch["labels"].shape[1]
        batch.batch["token_level_scores"] = (
            batch.batch["rewards"].unsqueeze(-1).repeat(1, seq_len)
        )

        # Non-stepwise mode: responses = input_ids
        batch.batch["responses"] = batch.batch["input_ids"]
        batch.batch["response_mask"] = batch.batch["labels"] != -100
        batch.meta_info["use_stepwise_logprob"] = False

        # Add global token count
        batch.meta_info["global_token_num"] = (
            torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        )

        logger.info(f"Final evaluation results: {eval_results}")
        logger.info(f"Final format rewards: {format_rewards}")

        return batch

    def _apply_retry_with_plan(
        self,
        initial_batch: DataProto,
        task_configs: List[Dict],
        rollout_n: int,
        performance_logger: Optional[Any] = None,
        mode: str = 'training'
    ) -> DataProto:
        """
        Apply retry with plan injection for completely failed tasks.

        Delegates to PlanInjectionService for all retry logic.

        Args:
            initial_batch: Batch from initial K-round processing
            task_configs: Original task configs (size N)
            rollout_n: Number of rollouts per task
            performance_logger: Optional performance logger
            mode: Execution mode

        Returns:
            Modified batch with retry replacements (or original if no retries)
        """
        if self.plan_injection_service is None:
            logger.warning("Plan injection service not initialized, skipping retry")
            return initial_batch

        return self.plan_injection_service.apply_retry_with_plan(
            initial_batch=initial_batch,
            task_configs=task_configs,
            rollout_n=rollout_n,
            rollout_service=self,  # Pass self for K-round processing
            performance_logger=performance_logger,
            mode=mode
        )

    def _setup_performance_monitoring(
        self,
        task_configs,
        cur_env_workers,
        performance_logger
    ) -> bool:
        """Setup performance monitoring for first worker."""
        perf_config = getattr(self.config, "performance_monitoring", None)
        perf_enabled = perf_config and getattr(perf_config, "enabled", False)

        if perf_enabled and cur_env_workers:
            first_task_id = task_configs[0]["id"] if task_configs else "batch_first"
            ray.get(cur_env_workers[0].enable_performance_monitoring.remote(first_task_id))
            logger.info(f"Enabled performance monitoring on first worker for task {first_task_id}")

        return perf_enabled

    def _cleanup_performance_monitoring(self, first_worker, performance_logger):
        """Cleanup performance monitoring after round completion."""
        ray.get(first_worker.disable_performance_monitoring.remote())
        logger.info("Disabled performance monitoring on first worker")
