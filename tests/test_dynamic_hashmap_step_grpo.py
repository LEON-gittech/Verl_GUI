"""
Test dynamic hashmap update logic for step-GRPO mode with reconstruction.

This test verifies that step-level old_log_probs and entropy are correctly
aggregated back to trace-level using trace_index mapping, even after reordering.
"""

import pytest
import torch
import numpy as np
from typing import Dict, List
from collections import defaultdict

from verl.protocol import DataProto
from verl.trainer.services.trace_replacement_service import TraceReplacementService
from verl.trainer.expert_hashmap import ExpertHashMap


class MockConfig:
    """Mock configuration for testing."""
    class Algorithm:
        enable_dynamic_hashmap = True
        dynamic_hashmap_update_freq = 1
        dynamic_hashmap_update_strategy = "highest_oldlogprob"
        dynamic_hashmap_filter_repetition = False  # Disable for simplicity

    class Worker:
        class RolloutConfig:
            use_obs_messages_reconstruction = True
            n = 8  # rollout_n for GRPO group normalization
        rollout = RolloutConfig()

    class Data:
        pad_token_id = 0

    algorithm = Algorithm()
    worker = Worker()
    data = Data()


def create_trace_level_batch(
    num_traces: int = 3,
    steps_per_trace: List[int] = [3, 2, 4],
    seq_len: int = 10,
    device: str = "cpu"
) -> DataProto:
    """
    Create a mock trace-level batch (nested structure).

    Args:
        num_traces: Number of traces
        steps_per_trace: List of step counts for each trace
        seq_len: Sequence length per step
        device: Device for tensors

    Returns:
        DataProto with trace-level nested structure
    """
    assert len(steps_per_trace) == num_traces, "steps_per_trace must match num_traces"

    device = torch.device(device)

    # Create nested structure (trace-level)
    input_ids = []
    attention_mask = []
    labels = []
    position_ids = []
    response_mask = []
    obs_messages = []

    # Create trace-level scalars
    rewards = torch.rand(num_traces, device=device)
    eval_results = (rewards > 0.5).float()  # Some successful, some failed
    task_ids = [f"task_{i}" for i in range(num_traces)]

    for trace_idx in range(num_traces):
        trace_input_ids = []
        trace_attention_mask = []
        trace_labels = []
        trace_position_ids = []
        trace_response_mask = []
        trace_obs_messages = []

        for step_idx in range(steps_per_trace[trace_idx]):
            # Create random tensors for this step
            step_input_ids = torch.randint(0, 1000, (seq_len,), device=device)
            step_attention_mask = torch.ones(seq_len, device=device)
            step_labels = torch.randint(0, 1000, (seq_len,), device=device)
            step_position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(3, -1)  # [3, seq_len] for Qwen2-VL
            step_response_mask = torch.cat([
                torch.zeros(seq_len // 2, device=device),  # First half is prompt
                torch.ones(seq_len - seq_len // 2, device=device)  # Second half is response
            ])

            trace_input_ids.append(step_input_ids)
            trace_attention_mask.append(step_attention_mask)
            trace_labels.append(step_labels)
            trace_position_ids.append(step_position_ids)
            trace_response_mask.append(step_response_mask)
            trace_obs_messages.append([{"type": "text", "text": f"trace{trace_idx}_step{step_idx}"}])

        input_ids.append(trace_input_ids)
        attention_mask.append(trace_attention_mask)
        labels.append(trace_labels)
        position_ids.append(trace_position_ids)
        response_mask.append(trace_response_mask)
        obs_messages.append(trace_obs_messages)

    # Create DataProto
    batch = DataProto.from_dict(
        tensors={
            "rewards": rewards,
            "eval_results": eval_results,
        },
        non_tensors={
            "task_id": task_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "obs_messages": obs_messages,
        }
    )

    return batch


def flatten_to_step_level(batch: DataProto, device: str = "cpu") -> tuple:
    """
    Flatten trace-level batch to step-level (simulating prepare_stepwise_flat_batch).

    Returns:
        (flat_batch, trace_index, step_index)
    """
    device = torch.device(device)

    # Extract nested data
    nested_input_ids = batch.non_tensor_batch["input_ids"]
    nested_response_mask = batch.non_tensor_batch["response_mask"]

    num_traces = len(nested_input_ids)

    # Flatten
    flat_input_ids = []
    flat_response_mask = []
    trace_index_list = []
    step_index_list = []

    for trace_idx in range(num_traces):
        num_steps = len(nested_input_ids[trace_idx])
        for step_idx in range(num_steps):
            flat_input_ids.append(nested_input_ids[trace_idx][step_idx])
            flat_response_mask.append(nested_response_mask[trace_idx][step_idx])
            trace_index_list.append(trace_idx)
            step_index_list.append(step_idx)

    # Stack into tensors
    flat_input_ids_tensor = torch.stack(flat_input_ids)
    flat_response_mask_tensor = torch.stack(flat_response_mask)
    trace_index = torch.tensor(trace_index_list, dtype=torch.long, device=device)
    step_index = torch.tensor(step_index_list, dtype=torch.long, device=device)

    return flat_input_ids_tensor, flat_response_mask_tensor, trace_index, step_index


def create_step_level_metrics(
    num_steps: int,
    seq_len: int,
    device: str = "cpu"
) -> tuple:
    """
    Create mock step-level old_log_probs and entropy.

    Returns:
        (old_log_probs, entropy) both with shape [num_steps, seq_len]
    """
    device = torch.device(device)

    # Create random but deterministic metrics
    old_log_probs = -torch.rand(num_steps, seq_len, device=device) * 2  # Range [-2, 0]
    entropy = torch.rand(num_steps, seq_len, device=device)  # Range [0, 1]

    return old_log_probs, entropy


def reorder_batch(
    flat_input_ids: torch.Tensor,
    flat_response_mask: torch.Tensor,
    trace_index: torch.Tensor,
    step_index: torch.Tensor,
    old_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    reorder_idx: List[int]
) -> tuple:
    """
    Reorder batch (simulating _balance_batch).

    Returns:
        (reordered tensors...)
    """
    reorder_tensor = torch.tensor(reorder_idx, dtype=torch.long)

    return (
        flat_input_ids[reorder_tensor],
        flat_response_mask[reorder_tensor],
        trace_index[reorder_tensor],
        step_index[reorder_tensor],
        old_log_probs[reorder_tensor],
        entropy[reorder_tensor]
    )


def aggregate_metrics_manually(
    trace_idx: int,
    trace_index: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask_nested: List[List[torch.Tensor]]
) -> float:
    """
    Manually compute expected mean old_log_prob for a trace.
    This is the ground truth for testing.
    """
    # Find steps belonging to this trace
    step_mask = (trace_index == trace_idx)
    trace_step_indices = torch.where(step_mask)[0]

    if len(trace_step_indices) == 0:
        return 0.0

    # Gather old_log_probs for this trace's steps
    trace_old_lps = old_log_probs[trace_step_indices]

    # Flatten response masks for this trace
    trace_response_masks = []
    for step_tensor in response_mask_nested[trace_idx]:
        trace_response_masks.append(step_tensor.flatten())
    flat_mask = torch.cat(trace_response_masks)

    # Match length
    total_len = trace_old_lps.numel()
    if len(flat_mask) > total_len:
        flat_mask = flat_mask[:total_len]
    elif len(flat_mask) < total_len:
        flat_mask = torch.cat([
            flat_mask,
            torch.zeros(total_len - len(flat_mask), device=flat_mask.device)
        ])

    # Ensure same device
    if flat_mask.device != trace_old_lps.device:
        flat_mask = flat_mask.to(trace_old_lps.device)

    # Compute masked mean
    valid_tokens = flat_mask.sum()
    if valid_tokens > 0:
        mean_old_lp = (trace_old_lps.flatten() * flat_mask).sum() / valid_tokens
        return mean_old_lp.item()
    else:
        return trace_old_lps.mean().item()


class TestDynamicHashmapStepGRPO:
    """Test suite for dynamic hashmap update with step-GRPO."""

    def test_trace_index_mapping_basic(self):
        """Test basic trace_index mapping without reordering."""
        # Create trace-level batch
        batch = create_trace_level_batch(
            num_traces=3,
            steps_per_trace=[3, 2, 4],
            seq_len=10
        )

        # Flatten to step-level
        flat_input_ids, flat_response_mask, trace_index, step_index = flatten_to_step_level(batch)

        # Verify trace_index
        expected_trace_index = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long)
        assert torch.equal(trace_index, expected_trace_index), \
            f"trace_index mismatch: {trace_index} vs {expected_trace_index}"

        # Verify step_index
        expected_step_index = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2, 3], dtype=torch.long)
        assert torch.equal(step_index, expected_step_index), \
            f"step_index mismatch: {step_index} vs {expected_step_index}"

    def test_trace_index_after_reordering(self):
        """Test that trace_index values are preserved after reordering."""
        # Create trace-level batch
        batch = create_trace_level_batch(
            num_traces=3,
            steps_per_trace=[3, 2, 4],
            seq_len=10
        )

        # Flatten to step-level
        flat_input_ids, flat_response_mask, trace_index, step_index = flatten_to_step_level(batch)

        # Create step-level metrics
        num_steps = len(trace_index)
        old_log_probs, entropy = create_step_level_metrics(num_steps, seq_len=10)

        # Reorder (simulate balancing)
        reorder_idx = [0, 3, 1, 5, 2, 4, 6, 7, 8]  # Example reordering
        (flat_input_ids_r, flat_response_mask_r, trace_index_r, step_index_r,
         old_log_probs_r, entropy_r) = reorder_batch(
            flat_input_ids, flat_response_mask, trace_index, step_index,
            old_log_probs, entropy, reorder_idx
        )

        # Verify trace_index values are preserved (just reordered)
        expected_trace_index_r = trace_index[torch.tensor(reorder_idx)]
        assert torch.equal(trace_index_r, expected_trace_index_r), \
            "trace_index values changed after reordering"

        # Verify we can still find all steps for each trace
        for trace_idx in range(3):
            steps_before = (trace_index == trace_idx).sum()
            steps_after = (trace_index_r == trace_idx).sum()
            assert steps_before == steps_after, \
                f"Trace {trace_idx}: step count changed after reordering"

    def test_metric_aggregation_with_reordering(self):
        """Test that metrics are correctly aggregated even after reordering."""
        # Create trace-level batch
        batch = create_trace_level_batch(
            num_traces=3,
            steps_per_trace=[3, 2, 4],
            seq_len=10
        )

        # Flatten to step-level
        flat_input_ids, flat_response_mask, trace_index, step_index = flatten_to_step_level(batch)

        # Create step-level metrics
        num_steps = len(trace_index)
        old_log_probs, entropy = create_step_level_metrics(num_steps, seq_len=10)

        # Compute expected metrics BEFORE reordering
        expected_metrics = {}
        for trace_idx in range(3):
            expected_metrics[trace_idx] = aggregate_metrics_manually(
                trace_idx, trace_index, old_log_probs,
                batch.non_tensor_batch["response_mask"]
            )

        # Reorder
        reorder_idx = [0, 3, 1, 5, 2, 4, 6, 7, 8]
        (_, _, trace_index_r, _, old_log_probs_r, _) = reorder_batch(
            flat_input_ids, flat_response_mask, trace_index, step_index,
            old_log_probs, entropy, reorder_idx
        )

        # Compute metrics AFTER reordering (using reordered trace_index)
        actual_metrics = {}
        for trace_idx in range(3):
            actual_metrics[trace_idx] = aggregate_metrics_manually(
                trace_idx, trace_index_r, old_log_probs_r,
                batch.non_tensor_batch["response_mask"]
            )

        # Verify metrics match
        for trace_idx in range(3):
            assert abs(expected_metrics[trace_idx] - actual_metrics[trace_idx]) < 1e-5, \
                f"Trace {trace_idx}: metric mismatch after reordering " \
                f"(expected={expected_metrics[trace_idx]:.6f}, actual={actual_metrics[trace_idx]:.6f})"

    def test_hashmap_update_integration(self):
        """Integration test with actual TraceReplacementService."""
        # Create trace-level batch with successful traces
        batch = create_trace_level_batch(
            num_traces=3,
            steps_per_trace=[3, 2, 4],
            seq_len=10
        )

        # Make all traces successful for hashmap update
        batch.batch["eval_results"] = torch.ones(3)

        # Flatten and create metrics
        flat_input_ids, flat_response_mask, trace_index, step_index = flatten_to_step_level(batch)
        num_steps = len(trace_index)
        old_log_probs, entropy = create_step_level_metrics(num_steps, seq_len=10)

        # Reorder
        reorder_idx = [0, 3, 1, 5, 2, 4, 6, 7, 8]
        (_, _, trace_index_r, _, old_log_probs_r, entropy_r) = reorder_batch(
            flat_input_ids, flat_response_mask, trace_index, step_index,
            old_log_probs, entropy, reorder_idx
        )

        # Create service
        expert_hashmap = ExpertHashMap()
        config = MockConfig()
        service = TraceReplacementService(
            expert_hashmap=expert_hashmap,
            config=config,
            tokenizer=None
        )

        # Call update_expert_hashmap
        update_stats = service.update_expert_hashmap(
            batch=batch,
            trace_index=trace_index_r,
            global_step=0,
            old_log_probs=old_log_probs_r,
            entropy=entropy_r,
            strategy="highest_oldlogprob"
        )

        # Verify update happened
        assert update_stats["num_updates"] > 0, "No hashmap updates occurred"
        assert update_stats["num_new_tasks"] == 3, f"Expected 3 new tasks, got {update_stats['num_new_tasks']}"

        # Verify each task was added to hashmap
        for task_id in batch.non_tensor_batch["task_id"]:
            assert expert_hashmap.has_expert_trace(task_id), \
                f"Task {task_id} not found in hashmap after update"

    def test_strategy_selection(self):
        """Test different selection strategies with reordered data."""
        # Create batch with varying step counts
        batch = create_trace_level_batch(
            num_traces=3,
            steps_per_trace=[2, 4, 3],  # Different lengths
            seq_len=10
        )
        batch.batch["eval_results"] = torch.ones(3)  # All successful

        # Use same task_id for all traces to test selection
        batch.non_tensor_batch["task_id"] = ["same_task"] * 3

        # Flatten and create metrics
        flat_input_ids, flat_response_mask, trace_index, step_index = flatten_to_step_level(batch)
        num_steps = len(trace_index)
        old_log_probs, entropy = create_step_level_metrics(num_steps, seq_len=10)

        # Manually set different mean values for each trace
        # Trace 0 (steps 0-1): low old_log_prob
        old_log_probs[0:2] = -2.0
        # Trace 1 (steps 2-5): high old_log_prob
        old_log_probs[2:6] = -0.5
        # Trace 2 (steps 6-8): medium old_log_prob
        old_log_probs[6:9] = -1.0

        # Reorder
        reorder_idx = [0, 2, 4, 1, 3, 5, 6, 7, 8]  # Mix up the order
        (_, _, trace_index_r, _, old_log_probs_r, entropy_r) = reorder_batch(
            flat_input_ids, flat_response_mask, trace_index, step_index,
            old_log_probs, entropy, reorder_idx
        )

        # Test shortest_step strategy (should select trace 0 with 2 steps)
        expert_hashmap = ExpertHashMap()
        config = MockConfig()
        config.algorithm.dynamic_hashmap_update_strategy = "shortest_step"
        service = TraceReplacementService(expert_hashmap, config, None)

        update_stats = service.update_expert_hashmap(
            batch=batch, trace_index=trace_index_r,
            global_step=0, old_log_probs=old_log_probs_r,
            entropy=entropy_r, strategy="shortest_step"
        )

        assert expert_hashmap.get_trace_length("same_task") == 2, \
            "shortest_step should select trace with 2 steps"

        # Test highest_oldlogprob strategy (should select trace 1 with -0.5 mean)
        expert_hashmap2 = ExpertHashMap()
        service2 = TraceReplacementService(expert_hashmap2, config, None)

        update_stats2 = service2.update_expert_hashmap(
            batch=batch, trace_index=trace_index_r,
            global_step=0, old_log_probs=old_log_probs_r,
            entropy=entropy_r, strategy="highest_oldlogprob"
        )

        assert expert_hashmap2.get_trace_length("same_task") == 4, \
            "highest_oldlogprob should select trace with 4 steps (highest mean old_log_prob)"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "-s"])
