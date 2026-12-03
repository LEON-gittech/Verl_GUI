"""
Trace replacement service for expert trace augmentation.

This module provides a service for replacing failed traces with expert demonstrations
from a hashmap, supporting both traditional and LUFFY (mixed-policy) modes.
"""

import logging
import random
import torch
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any

from rouge_score import rouge_scorer

from verl.protocol import DataProto
from verl.trainer.expert_hashmap import ExpertHashMap, ExpertStep
from verl.trainer.utils.expert_trace_exporter import ExpertTraceExporter


class TraceReplacementService:
    """
    Service for replacing failed traces with expert demonstrations.

    Supports two modes:
    - Traditional: Replace only completely failed tasks (all traces reward <= 0)
    - LUFFY: Mixed-policy training with off-policy traces (replace lowest-reward trace per task)
    """

    def __init__(
        self,
        expert_hashmap: Optional[ExpertHashMap],
        config,
        tokenizer=None
    ):
        """
        Initialize trace replacement service.

        Args:
            expert_hashmap: ExpertHashMap containing expert traces by task_id
            config: Training configuration (PPOConfig)
            tokenizer: Optional tokenizer for decoding token IDs to text (for logging)
        """
        self.expert_hashmap = expert_hashmap
        self.config = config
        self.tokenizer = tokenizer
        self.luffy_mode = getattr(config.algorithm, 'luffy_mode', False)
        # When True, LUFFY only replaces traces for groups where ALL traces failed
        # (like traditional mode) but still uses LUFFY's lowest-reward selection strategy
        self.luffy_only_all_fail = getattr(config.algorithm, 'luffy_only_all_fail', False)

        # Initialize ROUGE scorer for repetition detection (reusable instance)
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)

        # Initialize trace exporter for saving updated/new/repetitive traces
        self.trace_exporter = ExpertTraceExporter(tokenizer=tokenizer)

    def _compute_rouge_l_similarity(self, text1: str, text2: str) -> float:
        """
        Compute ROUGE-L F1 score using the rouge-score library.

        Args:
            text1: First text string (reference)
            text2: Second text string (candidate)

        Returns:
            ROUGE-L F1 score between 0 and 1
        """
        if not text1 or not text2:
            return 0.0

        scores = self.rouge_scorer.score(text1, text2)
        return scores['rougeL'].fmeasure

    def _decode_step_response(self, batch: DataProto, trace_idx: int, step_idx: int) -> str:
        """
        Decode response tokens to text for a specific step.

        Uses response_mask to extract only the response tokens (not prompt).

        Args:
            batch: DataProto containing trace data
            trace_idx: Index of the trace
            step_idx: Index of the step within the trace

        Returns:
            Decoded response text
        """
        responses = batch.non_tensor_batch.get("responses")
        response_masks = batch.non_tensor_batch.get("response_mask")

        if responses is None:
            return ""

        try:
            response_tensor = responses[trace_idx][step_idx]

            # Get response mask if available
            response_mask = None
            if response_masks is not None:
                response_mask = response_masks[trace_idx][step_idx]

            # Extract only response tokens (where mask == 1) if mask available
            if response_mask is not None and isinstance(response_mask, torch.Tensor):
                response_token_ids = response_tensor[response_mask.bool()]
            else:
                response_token_ids = response_tensor

            # Decode using tokenizer if available
            if self.tokenizer is not None:
                return self.tokenizer.decode(response_token_ids.tolist(), skip_special_tokens=True)
            else:
                # Fallback: return truncated string representation
                return str(response_token_ids.tolist())[:500]

        except Exception as e:
            logging.warning(f"Failed to decode step response: {e}")
            return ""

    def _check_trace_repetition(self, batch: DataProto, trace_idx: int, sim_threshold: float = 0.8) -> dict:
        """
        Check if a trace has repetitive last three steps using ROUGE-L similarity.

        A trace is considered repetitive if BOTH consecutive pairs show high similarity:
        - step[-1] vs step[-2] similarity > threshold
        - step[-2] vs step[-3] similarity > threshold

        Args:
            batch: DataProto containing trace data
            trace_idx: Index of the trace to check
            sim_threshold: Similarity threshold (filter if similarity > threshold)

        Returns:
            Dict with keys: is_repetitive, trace_idx, similarity_1_2, similarity_2_3,
                           last_response, second_last_response, third_last_response
        """
        import re

        result = {
            "trace_idx": trace_idx,
            "is_repetitive": False,
            "similarity_1_2": 0.0,  # step[-1] vs step[-2]
            "similarity_2_3": 0.0,  # step[-2] vs step[-3]
            "last_response": None,
            "second_last_response": None,
            "third_last_response": None,
        }

        # Get responses for this trace (nested: [step_idx] -> tensor)
        responses = batch.non_tensor_batch.get("responses", None)
        if responses is None:
            return result

        trace_responses = responses[trace_idx]
        num_steps = len(trace_responses)

        # Need at least 3 steps to check repetition across last 3 steps
        if num_steps < 3:
            return result

        def extract_thought(text: str) -> str:
            """Extract Thought portion from response text."""
            if not text:
                return ""
            # Extract Thought portion using regex
            thought_match = re.search(r'Thought:\s*(.+?)(?:Action:|$)', text, re.DOTALL | re.IGNORECASE)
            if thought_match:
                return thought_match.group(1).strip()
            return text

        # Decode last three responses to text
        last_response_text = self._decode_step_response(batch, trace_idx, num_steps - 1)
        second_last_response_text = self._decode_step_response(batch, trace_idx, num_steps - 2)
        third_last_response_text = self._decode_step_response(batch, trace_idx, num_steps - 3)

        # Extract Thought portions for similarity comparison
        last_thought = extract_thought(last_response_text)
        second_last_thought = extract_thought(second_last_response_text)
        third_last_thought = extract_thought(third_last_response_text)

        # Compute similarities for both consecutive pairs
        similarity_1_2 = self._compute_rouge_l_similarity(last_thought, second_last_thought)
        similarity_2_3 = self._compute_rouge_l_similarity(second_last_thought, third_last_thought)

        # Repetitive if BOTH consecutive pairs are highly similar
        is_repetitive = (similarity_1_2 > sim_threshold) and (similarity_2_3 > sim_threshold)

        result["is_repetitive"] = is_repetitive
        result["similarity_1_2"] = similarity_1_2
        result["similarity_2_3"] = similarity_2_3
        # Store decoded text (truncated for logging)
        result["last_response"] = last_response_text[:1000] if len(last_response_text) > 1000 else last_response_text
        result["second_last_response"] = second_last_response_text[:1000] if len(second_last_response_text) > 1000 else second_last_response_text
        result["third_last_response"] = third_last_response_text[:1000] if len(third_last_response_text) > 1000 else third_last_response_text

        return result

    def _filter_repetitive_traces_parallel(
        self,
        batch: DataProto,
        trace_indices: List[int],
        sim_threshold: float = 0.8,
        max_workers: int = 8,
        global_step: int = 0,
        save_repetitive: bool = True
    ) -> Tuple[List[int], int]:
        """
        Filter traces with repetitive last three steps in parallel.

        Args:
            batch: DataProto containing trace data
            trace_indices: List of trace indices to check
            sim_threshold: Similarity threshold (filter if similarity > threshold)
            max_workers: Maximum number of parallel workers
            global_step: Current global training step (for saving repetitive traces)
            save_repetitive: Whether to save one repetitive trace per task

        Returns:
            Tuple of (valid_trace_indices, num_filtered)
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if not trace_indices:
            return trace_indices, 0

        valid_indices = []
        num_filtered = 0

        # Track which tasks already have a repetitive trace saved (one per task)
        saved_repetitive_tasks = set()

        # Run repetition checks in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all checks
            future_to_idx = {
                executor.submit(self._check_trace_repetition, batch, idx, sim_threshold): idx
                for idx in trace_indices
            }

            # Collect results
            for future in as_completed(future_to_idx):
                result = future.result()
                trace_idx = result["trace_idx"]

                if result["is_repetitive"]:
                    num_filtered += 1
                    # Log only repetitive traces with decoded responses
                    last_resp = result.get('last_response', '') or ''
                    second_last_resp = result.get('second_last_response', '') or ''
                    third_last_resp = result.get('third_last_response', '') or ''
                    last_resp_preview = last_resp[:200] + '...' if len(last_resp) > 200 else last_resp
                    second_last_preview = second_last_resp[:200] + '...' if len(second_last_resp) > 200 else second_last_resp
                    third_last_preview = third_last_resp[:200] + '...' if len(third_last_resp) > 200 else third_last_resp
                    logging.info(
                        f"[RepetitionFilter] Trace {trace_idx} FILTERED: sim[-1,-2]={result['similarity_1_2']:.3f}, sim[-2,-3]={result['similarity_2_3']:.3f}\n"
                        f"  [Step -3]: {third_last_preview}\n"
                        f"  [Step -2]: {second_last_preview}\n"
                        f"  [Step -1]: {last_resp_preview}"
                    )
                    # Save one repetitive trace per task
                    if save_repetitive and "task_id" in batch.non_tensor_batch:
                        task_id = batch.non_tensor_batch["task_id"][trace_idx]
                        if task_id not in saved_repetitive_tasks:
                            self._save_repetitive_trace(batch, trace_idx, result["similarity"], global_step)
                            saved_repetitive_tasks.add(task_id)
                else:
                    valid_indices.append(trace_idx)

        return valid_indices, num_filtered

    def _is_trace_repetitive(self, batch: DataProto, trace_idx: int, sim_threshold: float = 0.8) -> bool:
        """
        Check if a trace has repetitive last three steps using ROUGE-L similarity.

        Note: This is a wrapper for backward compatibility. For batch processing,
        use _filter_repetitive_traces_parallel() instead.

        Args:
            batch: DataProto containing trace data
            trace_idx: Index of the trace to check
            sim_threshold: Similarity threshold (filter if similarity > threshold)

        Returns:
            True if last three steps are highly similar, False otherwise
        """
        result = self._check_trace_repetition(batch, trace_idx, sim_threshold)

        if result["is_repetitive"]:
            logging.info(
                f"[RepetitionFilter] Trace {trace_idx}: sim[-1,-2]={result['similarity_1_2']:.3f}, sim[-2,-3]={result['similarity_2_3']:.3f} > {sim_threshold}, filtered\n"
                f"  [Step -3]: {result['third_last_response']}\n"
                f"  [Step -2]: {result['second_last_response']}\n"
                f"  [Step -1]: {result['last_response']}"
            )

        return result["is_repetitive"]

    def _save_repetitive_trace(
        self,
        batch: DataProto,
        trace_idx: int,
        similarity: float,
        global_step: int
    ) -> bool:
        """
        Save a repetitive trace for debugging/analysis.

        Args:
            batch: DataProto containing trace data
            trace_idx: Index of the trace to save
            similarity: ROUGE-L similarity score that triggered filtering
            global_step: Current global training step

        Returns:
            True if save succeeded, False otherwise
        """
        try:
            task_id = batch.non_tensor_batch["task_id"][trace_idx]

            # Check if we have obs_messages (required for export)
            if "obs_messages" not in batch.non_tensor_batch:
                logging.warning(f"[RepetitionFilter] Cannot save trace {trace_idx}: missing obs_messages")
                return False

            obs_messages_traces = batch.non_tensor_batch["obs_messages"]
            num_steps = len(obs_messages_traces[trace_idx])

            # Extract steps from batch (reuse logic from update_expert_hashmap)
            steps = []
            for step_idx in range(num_steps):
                step = ExpertStep(
                    input_ids=batch.non_tensor_batch["input_ids"][trace_idx][step_idx],
                    attention_mask=batch.non_tensor_batch["attention_mask"][trace_idx][step_idx],
                    labels=batch.non_tensor_batch["labels"][trace_idx][step_idx],
                    position_ids=batch.non_tensor_batch["position_ids"][trace_idx][step_idx],
                    obs_messages=batch.non_tensor_batch["obs_messages"][trace_idx][step_idx],
                    response_mask=batch.non_tensor_batch.get("response_mask", [[None]])[trace_idx][step_idx] if "response_mask" in batch.non_tensor_batch else None,
                    responses=batch.non_tensor_batch.get("responses", [[None]])[trace_idx][step_idx] if "responses" in batch.non_tensor_batch else None,
                )
                steps.append(step)

            # Export using existing method with trace_type="repetitive"
            success = self.trace_exporter.export_trace(
                task_id=task_id,
                steps=steps,
                global_step=global_step,
                trace_type="repetitive"
            )

            if success:
                logging.info(f"[RepetitionFilter] Saved repetitive trace for task {task_id} (similarity={similarity:.3f})")

            return success

        except Exception as e:
            logging.warning(f"[RepetitionFilter] Failed to save repetitive trace {trace_idx}: {e}")
            return False

    def identify_failed_tasks(self, batch: DataProto) -> List[str]:
        """
        Identify which tasks failed in the rollout batch.

        A task is considered "failed" if ALL its traces have reward <= 0 (no successful traces)
        AND we have expert trace for it.

        Args:
            batch: DataProto from rollout containing task metadata and rewards

        Returns:
            List of task_ids for failed tasks (with no successful traces) that have expert traces
        """
        if self.expert_hashmap is None:
            return []

        # Get task metadata from batch
        task_ids = batch.non_tensor_batch.get("task_id", [])
        rewards = batch.batch.get("rewards", torch.zeros(len(batch)))

        # Convert to lists if needed
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()
        if isinstance(rewards, torch.Tensor):
            rewards = rewards.cpu().tolist()

        # Group traces by task_id to find tasks with NO successful traces
        task_rewards = defaultdict(list)
        for task_id, reward in zip(task_ids, rewards):
            task_rewards[task_id].append(reward)

        # Identify tasks with no successful traces (all rewards <= 0)
        failed_tasks = []
        for task_id, task_reward_list in task_rewards.items():
            # A task is failed only if ALL its traces failed
            if all(r <= 0.0 for r in task_reward_list):
                # Check if we have expert trace for this task
                if self.expert_hashmap.has_expert_trace(task_id):
                    failed_tasks.append(task_id)

        logging.info(f"Identified {len(failed_tasks)} failed tasks (with NO successful traces) with expert traces out of {len(task_rewards)} unique tasks ({len(batch)} total trajectories)")
        return failed_tasks

    def replace_failed_traces_with_experts(self, batch: DataProto) -> Tuple[int, int]:
        """
        Replace failed traces with expert traces using task_id-only lookup.

        This method directly replaces the nested step tensors in the batch for traces
        that failed (reward <= 0) with expert demonstration steps.

        Args:
            batch: DataProto with nested stepwise structure from rollout

        Returns:
            Tuple of (num_replaced, num_failed) for logging
        """
        if self.expert_hashmap is None:
            return 0, 0

        # Get task metadata
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if len(task_ids) == 0:
            return 0, 0

        # Convert to list if necessary
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        # Get rewards to identify failures
        rewards = batch.batch.get("rewards", torch.zeros(len(batch)))
        if isinstance(rewards, torch.Tensor):
            rewards = rewards.cpu().tolist()

        # Log incoming task IDs for debugging
        unique_incoming_tasks = list(set(task_ids))[:5]
        logging.info(f"[TraceReplace] Sample incoming task IDs from rollout (first 5): {unique_incoming_tasks}")

        # Log hashmap contents for debugging
        expert_task_ids = list(self.expert_hashmap.traces.keys())
        logging.info(f"[TraceReplace] Expert hashmap contains {len(self.expert_hashmap)} task IDs")
        logging.info(f"[TraceReplace] Sample expert task IDs (first 10): {expert_task_ids[:10]}")

        # Group traces by task_id to find tasks with NO successful traces
        task_rewards = defaultdict(list)
        for task_id, reward in zip(task_ids, rewards):
            task_rewards[task_id].append(reward)

        # Determine which tasks to augment with off-policy traces
        if self.luffy_mode:
            if self.luffy_only_all_fail:
                # LUFFY + only_all_fail: Only augment tasks with NO successful traces
                # (like traditional mode filtering, but uses LUFFY's lowest-reward selection)
                tasks_with_no_success = []
                tasks_with_no_success_and_no_expert = []
                for task_id, task_reward_list in task_rewards.items():
                    if all(r <= 0.0 for r in task_reward_list):
                        tasks_with_no_success.append(task_id)
                        if not self.expert_hashmap.has_expert_trace(task_id):
                            tasks_with_no_success_and_no_expert.append(task_id)

                if tasks_with_no_success:
                    logging.info(f"[LUFFY+only_all_fail] Tasks with NO successful traces: {len(tasks_with_no_success)} tasks")
                    logging.info(f"  Task IDs (no success): {tasks_with_no_success}")
                    if tasks_with_no_success_and_no_expert:
                        logging.warning(f"  Tasks without expert trace available: {len(tasks_with_no_success_and_no_expert)}")

                tasks_to_augment = tasks_with_no_success
                logging.info(f"[LUFFY] Mode enabled with only_all_fail=True: will augment {len(tasks_to_augment)} ALL-FAILED tasks with off-policy traces")
            else:
                # LUFFY mode: Always mix 1 off-policy trace per task (if expert available)
                tasks_to_augment = list(set(task_ids))  # All unique tasks
                logging.info(f"[LUFFY] Mode enabled: will augment ALL tasks with off-policy traces")
        else:
            # Traditional mode: Only replace for tasks with NO successful traces
            tasks_with_no_success = []
            tasks_with_no_success_and_no_expert = []
            for task_id, task_reward_list in task_rewards.items():
                if all(r <= 0.0 for r in task_reward_list):
                    tasks_with_no_success.append(task_id)
                    # Check if expert trace exists
                    if not self.expert_hashmap.has_expert_trace(task_id):
                        tasks_with_no_success_and_no_expert.append(task_id)

            # Log tasks with no successful traces
            if tasks_with_no_success:
                logging.info(f"Tasks with NO successful traces: {len(tasks_with_no_success)} tasks")
                logging.info(f"  Task IDs (no success): {tasks_with_no_success}")
                if tasks_with_no_success_and_no_expert:
                    logging.warning(f"  Tasks without expert trace available: {len(tasks_with_no_success_and_no_expert)}")
                    logging.warning(f"    Task IDs (no expert): {tasks_with_no_success_and_no_expert}")

            tasks_to_augment = tasks_with_no_success

        # Track off-policy trace indices for policy shaping
        off_policy_indices = []

        # Identify traces to replace with expert/off-policy traces
        num_failed = 0
        num_replaced = 0
        replaced_tasks = set()  # Track tasks that already had one trace replaced

        # Count failed traces for logging
        for reward in rewards:
            if reward <= 0.0:
                num_failed += 1

        # Group traces by task for LUFFY mode
        if self.luffy_mode:
            task_trace_map = {}  # task_id -> [(trace_idx, reward), ...]
            for trace_idx, (task_id, reward) in enumerate(zip(task_ids, rewards)):
                if task_id not in task_trace_map:
                    task_trace_map[task_id] = []
                task_trace_map[task_id].append((trace_idx, reward))

        for trace_idx, (task_id, reward) in enumerate(zip(task_ids, rewards)):
            # Skip if we've already replaced one trace for this task
            if task_id in replaced_tasks:
                continue

            # Check if this task should be augmented
            if task_id not in tasks_to_augment:
                continue

            # LUFFY mode: Replace lowest-reward trace for each task (not just failed ones)
            if self.luffy_mode:
                # Find the trace with lowest reward for this task
                task_traces = task_trace_map[task_id]
                lowest_reward_trace = min(task_traces, key=lambda x: x[1])
                lowest_trace_idx, lowest_reward = lowest_reward_trace

                # Only replace if this is the lowest-reward trace
                if trace_idx != lowest_trace_idx:
                    continue
            else:
                # Traditional mode: Only replace failed traces (reward <= 0)
                if reward > 0.0:
                    continue

            # Check if we have expert trace for this task_id
            if not self.expert_hashmap.has_expert_trace(task_id):
                continue

            # Get expert steps directly by task_id
            expert_steps = self.expert_hashmap.get_expert_steps(task_id)
            if not expert_steps:
                continue

            # Replace nested list of step tensors
            # Expert steps are dicts with keys: input_ids, labels, position_ids, etc.

            # Replace step-level tensor keys (nested lists in non_tensor_batch)
            tensor_keys = ["input_ids", "attention_mask", "labels", "position_ids"]
            for key in tensor_keys:
                if key in batch.non_tensor_batch and key in expert_steps[0]:
                    # Replace the nested list for this trace with expert steps
                    batch.non_tensor_batch[key][trace_idx] = [
                        expert_steps[step_idx][key] for step_idx in range(len(expert_steps))
                    ]

            # Replace response_mask and responses if present in both
            if "response_mask" in batch.non_tensor_batch:
                batch.non_tensor_batch["response_mask"][trace_idx] = [
                    expert_steps[step_idx].get("response_mask", expert_steps[step_idx]["attention_mask"])
                    for step_idx in range(len(expert_steps))
                ]

            if "responses" in batch.non_tensor_batch:
                batch.non_tensor_batch["responses"][trace_idx] = [
                    expert_steps[step_idx].get("responses", expert_steps[step_idx]["input_ids"])
                    for step_idx in range(len(expert_steps))
                ]

            # Replace multi-modal data with conditional branch based on mode
            # NEW PATH: obs_messages reconstruction mode
            if "obs_messages" in batch.non_tensor_batch:
                # Reconstruction mode: replace obs_messages
                # Expert steps should have "obs_messages" key
                if "obs_messages" not in expert_steps[0]:
                    raise ValueError(
                        f"Expert trace for task {task_id} missing 'obs_messages' key. "
                        f"Expert traces must match reconstruction mode structure."
                    )
                batch.non_tensor_batch["obs_messages"][trace_idx] = [
                    expert_steps[step_idx]["obs_messages"]
                    for step_idx in range(len(expert_steps))
                ]
            # OLD PATH: direct pixel_values mode
            elif "multi_modal_inputs" in batch.non_tensor_batch:
                # Direct mode: replace multi_modal_inputs (pixel_values)
                # Expert steps should have "pixel_values" and "image_grid_thw" keys
                if "pixel_values" not in expert_steps[0]:
                    raise ValueError(
                        f"Expert trace for task {task_id} missing 'pixel_values' key. "
                        f"Expert traces must match direct mode structure."
                    )
                batch.non_tensor_batch["multi_modal_inputs"][trace_idx] = [
                    {
                        "pixel_values": expert_steps[step_idx].get("pixel_values"),
                        "image_grid_thw": expert_steps[step_idx].get("image_grid_thw")
                    }
                    for step_idx in range(len(expert_steps))
                ]

            # Update trace-level scalar fields in batch.batch
            # Expert traces are successful by definition
            if "rewards" in batch.batch:
                batch.batch["rewards"][trace_idx] = 1.0
            if "eval_results" in batch.batch:
                batch.batch["eval_results"][trace_idx] = 1.0
            if "format_rewards" in batch.batch:
                batch.batch["format_rewards"][trace_idx] = 0.0

            num_replaced += 1
            replaced_tasks.add(task_id)  # Mark this task as having one trace replaced
            off_policy_indices.append(trace_idx)  # Track for policy shaping

            mode_str = "off-policy" if self.luffy_mode else "expert"
            logging.info(f"[TraceReplace] ✓ Replaced trace {trace_idx} (task_id={task_id}, reward={reward:.2f}) with {mode_str} trace ({len(expert_steps)} steps)")

        # Add boolean marker for each trace (for policy shaping and metrics)
        # Note: Use is_expert_trace (per-sample boolean) instead of off_policy_indices (list of indices)
        # because non_tensor_batch values must have length = batch_size for proper chunking
        import numpy as np
        is_expert_trace = np.zeros(len(batch), dtype=bool)
        for idx in off_policy_indices:
            is_expert_trace[idx] = True
        batch.non_tensor_batch["is_expert_trace"] = is_expert_trace

        # Summary logging
        if self.luffy_mode:
            if self.luffy_only_all_fail:
                mode_desc = "LUFFY mixed-policy (only_all_fail=True)"
            else:
                mode_desc = "LUFFY mixed-policy"
        else:
            mode_desc = "traditional trace replacement"
        logging.info(f"[TraceReplace] Summary ({mode_desc}): {num_replaced}/{num_failed} traces replaced")
        if self.luffy_mode:
            luffy_gamma = getattr(self.config.algorithm, 'luffy_gamma', 0.0)
            logging.info(f"[LUFFY] Off-policy traces: {len(off_policy_indices)} traces will use policy shaping (γ={luffy_gamma})")

        return num_replaced, num_failed

    def update_expert_hashmap(
        self,
        batch: DataProto,
        flat: Optional[DataProto] = None,
        trace_index: Optional[torch.Tensor] = None,
        global_step: int = 0,
        old_log_probs: Optional[torch.Tensor] = None,
        entropy: Optional[torch.Tensor] = None,
        strategy: str = "shortest_step"
    ) -> Dict[str, Any]:
        """
        Update expert hash map with best successful trace from current batch.

        Supports four strategies:
        - "random": Select randomly among successful traces
        - "shortest_step": Select trace with fewest steps (default)
        - "highest_oldlogprob": Select trace with highest mean old_log_prob
        - "lowest_entropy": Select trace with lowest mean entropy (most confident)

        Args:
            batch: Trace-level DataProto with nested structure
            flat: Flattened step-level DataProto (chronologically ordered)
            trace_index: Mapping from step indices to trace indices (after reordering) [num_steps]
            global_step: Current training step (for logging)
            old_log_probs: Step-level old_log_probs tensor [num_steps, seq_len]
            entropy: Step-level entropy tensor [num_steps, seq_len]
            strategy: Selection strategy ("random", "shortest_step", "highest_oldlogprob", or "lowest_entropy")

        Returns:
            Dictionary with update statistics
        """
        if self.expert_hashmap is None:
            return {"num_updates": 0, "reason": "no_expert_hashmap"}

        # Check if dynamic updates are enabled
        if not getattr(self.config.algorithm, 'enable_dynamic_hashmap', False):
            return {"num_updates": 0, "reason": "feature_disabled"}

        # Validate strategy
        valid_strategies = ["random", "shortest_step", "highest_oldlogprob", "lowest_entropy"]
        if strategy not in valid_strategies:
            logging.warning(f"[DynamicHashMap] Invalid strategy '{strategy}', using 'shortest_step'")
            strategy = "shortest_step"

        # Validate old_log_probs for highest_oldlogprob strategy
        if strategy == "highest_oldlogprob" and old_log_probs is None:
            logging.warning(f"[DynamicHashMap] 'highest_oldlogprob' strategy requires old_log_probs, falling back to 'shortest_step'")
            strategy = "shortest_step"

        # Validate entropy for lowest_entropy strategy
        if strategy == "lowest_entropy" and entropy is None:
            logging.warning(f"[DynamicHashMap] 'lowest_entropy' strategy requires entropy, falling back to 'shortest_step'")
            strategy = "shortest_step"

        logging.debug(f"[DynamicHashMap] Using strategy: {strategy}")

        # Convert trace_index to tensor if it's a numpy array
        if trace_index is not None and not isinstance(trace_index, torch.Tensor):
            trace_index = torch.from_numpy(trace_index)

        # Only for reconstruction mode
        use_reconstruction = getattr(self.config.worker.rollout, 'use_obs_messages_reconstruction', False)
        if not use_reconstruction:
            return {"num_updates": 0, "reason": "not_reconstruction_mode"}

        # Check if we have required fields (reconstruction mode)
        required_fields = ["obs_messages", "input_ids", "attention_mask", "labels", "position_ids"]
        missing_fields = [f for f in required_fields if f not in batch.non_tensor_batch]
        if missing_fields:
            logging.warning(f"[DynamicHashMap] Missing required fields in batch: {missing_fields}")
            return {"num_updates": 0, "reason": "missing_fields"}

        # Get task metadata
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if len(task_ids) == 0:
            return {"num_updates": 0, "reason": "no_task_ids"}

        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        # Get success indicators
        eval_results = batch.batch.get("eval_results", torch.zeros(len(batch)))
        if isinstance(eval_results, torch.Tensor):
            eval_results = eval_results.cpu().tolist()

        # Get trace data (nested: [trace_idx][step_idx])
        obs_messages_traces = batch.non_tensor_batch["obs_messages"]

        # Get is_expert_trace marker (set by trace replacement)
        # We must skip traces that were replaced with expert traces to avoid re-adding them
        is_expert_trace = batch.non_tensor_batch.get("is_expert_trace", None)

        # Get repetition filter config
        filter_repetition = getattr(self.config.algorithm, 'dynamic_hashmap_filter_repetition', True)
        sim_threshold = getattr(self.config.algorithm, 'dynamic_hashmap_repetition_sim_threshold', 0.8)

        # First pass: collect SUCCESSFUL non-expert trace indices
        # (Filter for success BEFORE repetition filter to avoid wasting compute on failed traces)
        candidate_trace_indices = []
        num_skipped_expert = 0
        num_skipped_failed = 0
        for trace_idx, task_id in enumerate(task_ids):
            # Skip traces that were replaced with expert traces
            if is_expert_trace is not None and is_expert_trace[trace_idx]:
                num_skipped_expert += 1
                continue
            # Skip failed traces (eval_result < 1.0) - they won't update hashmap anyway
            if eval_results[trace_idx] < 1.0:
                num_skipped_failed += 1
                continue
            candidate_trace_indices.append(trace_idx)

        logging.debug(f"[DynamicHashMap] Candidates: {len(candidate_trace_indices)} successful on-policy traces "
                     f"(skipped {num_skipped_expert} expert, {num_skipped_failed} failed)")

        # Apply parallel repetition filter (also saves one repetitive trace per task)
        num_skipped_repetitive = 0
        if filter_repetition and candidate_trace_indices:
            logging.info(f"[RepetitionFilter] Checking {len(candidate_trace_indices)} traces for repetition (threshold={sim_threshold})")
            valid_trace_indices, num_skipped_repetitive = self._filter_repetitive_traces_parallel(
                batch, candidate_trace_indices, sim_threshold,
                max_workers=32, global_step=global_step, save_repetitive=True
            )
            logging.info(f"[RepetitionFilter] Result: {len(valid_trace_indices)} valid, {num_skipped_repetitive} filtered as repetitive")
        else:
            valid_trace_indices = candidate_trace_indices

        # Group traces by task_id (only valid traces)
        task_traces = defaultdict(list)
        for trace_idx in valid_trace_indices:
            task_id = task_ids[trace_idx]
            eval_result = eval_results[trace_idx]
            num_steps = len(obs_messages_traces[trace_idx])

            trace_info = {
                "trace_idx": trace_idx,
                "eval_result": eval_result,
                "num_steps": num_steps,
            }

            # Compute mean old_log_prob for this trace if available
            # Since flat batch is now chronologically ordered, we can directly access step-level data
            if old_log_probs is not None and trace_index is not None and flat is not None:
                # Find steps belonging to this trace (now in chronological order!)
                step_mask = (trace_index == trace_idx)
                trace_step_indices = torch.where(step_mask)[0]

                if len(trace_step_indices) > 0:
                    # Gather old_log_probs for this trace's steps [num_trace_steps, seq_len]
                    trace_old_lps = old_log_probs[trace_step_indices]

                    # Get response_mask directly from flat batch (already step-level and aligned!)
                    response_mask_flat = flat.batch.get("response_mask", None) if flat.batch is not None else None
                    if response_mask_flat is not None:
                        # Extract response masks for this trace's steps
                        trace_response_masks = response_mask_flat[trace_step_indices]

                        # Compute masked mean
                        mask_bool = trace_response_masks.bool()
                        valid_tokens = mask_bool.sum()
                        if valid_tokens > 0:
                            mean_old_lp = trace_old_lps[mask_bool].mean()
                            trace_info["mean_old_logprob"] = mean_old_lp.item()
                        else:
                            trace_info["mean_old_logprob"] = trace_old_lps.mean().item()
                    else:
                        # No mask available, use simple mean
                        trace_info["mean_old_logprob"] = trace_old_lps.mean().item()

            # Compute mean entropy for this trace if available (for lowest_entropy strategy)
            # Since flat batch is now chronologically ordered, we can directly access step-level data
            if entropy is not None and trace_index is not None and flat is not None:
                # Find steps belonging to this trace (now in chronological order!)
                step_mask = (trace_index == trace_idx)
                trace_step_indices = torch.where(step_mask)[0]

                if len(trace_step_indices) > 0:
                    # Gather entropy for this trace's steps [num_trace_steps, seq_len]
                    trace_entropies = entropy[trace_step_indices]

                    # Get response_mask directly from flat batch (already step-level and aligned!)
                    response_mask_flat = flat.batch.get("response_mask", None) if flat.batch is not None else None
                    if response_mask_flat is not None:
                        # Extract response masks for this trace's steps
                        trace_response_masks = response_mask_flat[trace_step_indices]

                        # Compute masked mean
                        mask_bool = trace_response_masks.bool()
                        valid_tokens = mask_bool.sum()
                        if valid_tokens > 0:
                            mean_entropy = trace_entropies[mask_bool].mean()
                            trace_info["mean_entropy"] = mean_entropy.item()
                        else:
                            trace_info["mean_entropy"] = trace_entropies.mean().item()
                    else:
                        # No mask available, use simple mean
                        trace_info["mean_entropy"] = trace_entropies.mean().item()

            task_traces[task_id].append(trace_info)

        if num_skipped_expert > 0:
            logging.debug(f"[DynamicHashMap] Skipped {num_skipped_expert} expert-replaced traces (only updating with on-policy successes)")

        if num_skipped_repetitive > 0:
            logging.debug(f"[DynamicHashMap] Skipped {num_skipped_repetitive} repetitive traces (last 3 steps similarity > {sim_threshold})")

        update_stats = {
            "num_tasks_with_success": 0,
            "num_updates": 0,
            "num_new_tasks": 0,
            "num_replaced_tasks": 0,
            "updated_tasks": [],
        }

        for task_id, traces_info in task_traces.items():
            # All traces in task_traces are already successful (filtered earlier)
            if not traces_info:
                continue

            update_stats["num_tasks_with_success"] += 1

            # Select best trace based on strategy
            if strategy == "random":
                best_trace = random.choice(traces_info)
                logging.info(
                    f"[DynamicHashMap] Task {task_id}: randomly selected trace "
                    f"(steps={best_trace['num_steps']})"
                )
            elif strategy == "highest_oldlogprob":
                # Filter traces that have mean_old_logprob computed
                traces_with_lp = [t for t in traces_info if "mean_old_logprob" in t]
                if traces_with_lp:
                    # Select trace with highest mean old_log_prob
                    best_trace = max(traces_with_lp, key=lambda t: t["mean_old_logprob"])
                    logging.info(
                        f"[DynamicHashMap] Task {task_id}: selected trace with highest old_logprob "
                        f"(mean_lp={best_trace['mean_old_logprob']:.4f}, steps={best_trace['num_steps']})"
                    )
                else:
                    # Fallback to shortest if no old_log_probs available
                    best_trace = min(traces_info, key=lambda t: t["num_steps"])
                    logging.warning(
                        f"[DynamicHashMap] Task {task_id}: no old_logprob available, falling back to shortest"
                    )
            elif strategy == "lowest_entropy":
                # Filter traces that have mean_entropy computed
                traces_with_entropy = [t for t in traces_info if "mean_entropy" in t]
                if traces_with_entropy:
                    # Select trace with LOWEST mean entropy (most confident)
                    best_trace = min(traces_with_entropy, key=lambda t: t["mean_entropy"])
                    logging.info(
                        f"[DynamicHashMap] Task {task_id}: selected trace with lowest entropy "
                        f"(mean_entropy={best_trace['mean_entropy']:.4f}, steps={best_trace['num_steps']})"
                    )
                else:
                    # Fallback to shortest if no entropy available
                    best_trace = min(traces_info, key=lambda t: t["num_steps"])
                    logging.warning(
                        f"[DynamicHashMap] Task {task_id}: no entropy available, falling back to shortest"
                    )
            else:
                # Default: shortest_step strategy
                best_trace = min(traces_info, key=lambda t: t["num_steps"])

            new_num_steps = best_trace["num_steps"]
            trace_idx = best_trace["trace_idx"]

            # Log the last two responses of the trace being used to update hashmap
            if new_num_steps >= 2:
                last_resp = self._decode_step_response(batch, trace_idx, new_num_steps - 1)
                second_last_resp = self._decode_step_response(batch, trace_idx, new_num_steps - 2)
                last_resp_preview = last_resp[:200] + '...' if len(last_resp) > 200 else last_resp
                second_last_preview = second_last_resp[:200] + '...' if len(second_last_resp) > 200 else second_last_resp
                logging.info(
                    f"[DynamicHashMap] Trace {trace_idx} selected for task {task_id} ({new_num_steps} steps):\n"
                    f"  [Step -2]: {second_last_preview}\n"
                    f"  [Step -1]: {last_resp_preview}"
                )

            # Check if task already has expert trace (for logging only)
            current_length = self.expert_hashmap.get_trace_length(task_id)
            is_new_task = (current_length is None)

            # Extract new expert steps with all required fields from batch
            new_expert_steps: List[ExpertStep] = []
            for step_idx in range(new_num_steps):
                step = ExpertStep(
                    input_ids=batch.non_tensor_batch["input_ids"][trace_idx][step_idx],
                    attention_mask=batch.non_tensor_batch["attention_mask"][trace_idx][step_idx],
                    labels=batch.non_tensor_batch["labels"][trace_idx][step_idx],
                    position_ids=batch.non_tensor_batch["position_ids"][trace_idx][step_idx],
                    obs_messages=batch.non_tensor_batch["obs_messages"][trace_idx][step_idx],
                    response_mask=batch.non_tensor_batch.get("response_mask", [None] * len(batch))[trace_idx][step_idx] if "response_mask" in batch.non_tensor_batch else None,
                    responses=batch.non_tensor_batch.get("responses", [None] * len(batch))[trace_idx][step_idx] if "responses" in batch.non_tensor_batch else None,
                    loss_mask=batch.non_tensor_batch.get("loss_mask", [None] * len(batch))[trace_idx][step_idx] if "loss_mask" in batch.non_tensor_batch else None,
                )
                new_expert_steps.append(step)

            # Update the trace using the new API
            self.expert_hashmap.update_trace(task_id, new_expert_steps)

            # Export the trace to JSONL format
            try:
                self.trace_exporter.export_trace(
                    task_id=task_id,
                    steps=new_expert_steps,
                    global_step=global_step,
                    trace_type="new" if is_new_task else "updated"
                )
            except Exception as e:
                logging.warning(f"Failed to export trace for task {task_id}: {e}")
                # Don't crash training if export fails

            if is_new_task:
                update_stats["num_new_tasks"] += 1
                logging.info(
                    f"[DynamicHashMap] ✓ Added NEW task {task_id}: "
                    f"{new_num_steps} steps (from {len(traces_info)} successful traces, "
                    f"global_step={global_step})"
                )
            else:
                update_stats["num_replaced_tasks"] += 1
                logging.info(
                    f"[DynamicHashMap] ✓ Replaced task {task_id}: "
                    f"{current_length} → {new_num_steps} steps "
                    f"(from {len(traces_info)} successful traces, "
                    f"global_step={global_step})"
                )

            update_stats["num_updates"] += 1
            update_stats["updated_tasks"].append({
                "task_id": task_id,
                "trace_idx": trace_idx,  # Track which trace was selected
                "old_length": current_length if not is_new_task else None,
                "new_length": new_num_steps,
                "is_new_task": is_new_task,
                "num_successful_candidates": len(traces_info),
            })

        # Log detailed summary
        total_traces = len(task_ids)
        num_successful_onpolicy = len(candidate_trace_indices)
        num_valid_after_filter = len(valid_trace_indices)

        logging.info(
            f"[DynamicHashMap] ===== Summary =====\n"
            f"  Total traces in batch: {total_traces}\n"
            f"  ├─ Skipped (expert-replaced): {num_skipped_expert}\n"
            f"  ├─ Skipped (failed): {num_skipped_failed}\n"
            f"  └─ Successful on-policy: {num_successful_onpolicy}\n"
            f"  After repetition filter:\n"
            f"  ├─ Filtered (repetitive): {num_skipped_repetitive}\n"
            f"  └─ Valid for hashmap: {num_valid_after_filter}\n"
            f"  Hashmap updates:\n"
            f"  ├─ New tasks added: {update_stats['num_new_tasks']}\n"
            f"  ├─ Tasks replaced: {update_stats['num_replaced_tasks']}\n"
            f"  └─ Total exported: {update_stats['num_updates']}"
        )

        return update_stats
