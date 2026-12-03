"""
Test trace replacement logic for step-GRPO mode with reconstruction.

This test verifies that:
1. Trace replacement happens at trace-level (before flatten)
2. is_expert_trace marker propagates correctly to is_expert_step
3. Markers are preserved through balancing/reordering
4. Hashmap update correctly filters expert traces
5. Metrics correctly separate on-policy vs off-policy traces
"""

import pytest
import torch
import numpy as np
from typing import Dict, List

from verl.protocol import DataProto
from verl.trainer.services.trace_replacement_service import TraceReplacementService
from verl.trainer.expert_hashmap import ExpertHashMap, ExpertStep
from verl.trainer.processing.stepwise_flatten import prepare_stepwise_flat_batch


class MockConfig:
    """Mock configuration for testing."""
    class Algorithm:
        enable_trace_replacement = True
        luffy_mode = False
        luffy_only_all_fail = False
        enable_dynamic_hashmap = True
        dynamic_hashmap_update_freq = 1
        dynamic_hashmap_filter_repetition = False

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


def create_expert_hashmap_with_tasks(task_ids: List[str], num_steps: int = 2) -> ExpertHashMap:
    """Create expert hashmap with mock expert traces."""
    expert_hashmap = ExpertHashMap()

    for task_id in task_ids:
        expert_steps = []
        for step_idx in range(num_steps):
            step = ExpertStep(
                input_ids=torch.randint(0, 1000, (10,)),
                attention_mask=torch.ones(10),
                labels=torch.randint(0, 1000, (10,)),
                position_ids=torch.arange(10).unsqueeze(0).expand(3, -1),
                obs_messages=[{"type": "text", "text": f"expert_{task_id}_step{step_idx}"}],
                response_mask=torch.ones(10),
                responses=torch.randint(0, 1000, (10,)),
            )
            expert_steps.append(step)

        expert_hashmap.update_trace(task_id, expert_steps)

    return expert_hashmap


def create_batch_with_failed_traces(
    num_traces: int = 4,
    failed_indices: List[int] = [1, 3],
    steps_per_trace: int = 3
) -> DataProto:
    """Create a batch where some traces failed (will be replaced)."""
    device = torch.device("cpu")

    # Create nested structure
    input_ids = []
    attention_mask = []
    labels = []
    position_ids = []
    response_mask = []
    obs_messages = []
    task_ids = []
    rewards = []

    for trace_idx in range(num_traces):
        # Failed traces get reward <= 0
        is_failed = trace_idx in failed_indices
        reward = 0.0 if is_failed else 1.0
        rewards.append(reward)

        task_id = f"task_{trace_idx}"
        task_ids.append(task_id)

        trace_input_ids = []
        trace_attention_mask = []
        trace_labels = []
        trace_position_ids = []
        trace_response_mask = []
        trace_obs_messages = []

        for step_idx in range(steps_per_trace):
            trace_input_ids.append(torch.randint(0, 1000, (10,), device=device))
            trace_attention_mask.append(torch.ones(10, device=device))
            trace_labels.append(torch.randint(0, 1000, (10,), device=device))
            trace_position_ids.append(torch.arange(10, device=device).unsqueeze(0).expand(3, -1))
            trace_response_mask.append(torch.ones(10, device=device))
            trace_obs_messages.append([{"type": "text", "text": f"trace{trace_idx}_step{step_idx}"}])

        input_ids.append(trace_input_ids)
        attention_mask.append(trace_attention_mask)
        labels.append(trace_labels)
        position_ids.append(trace_position_ids)
        response_mask.append(trace_response_mask)
        obs_messages.append(trace_obs_messages)

    batch = DataProto.from_dict(
        tensors={
            "rewards": torch.tensor(rewards, device=device),
            "eval_results": torch.tensor([1.0 if r > 0 else 0.0 for r in rewards], device=device),
        },
        non_tensors={
            "task_id": task_ids,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "obs_messages": obs_messages,
        },
        meta_info={"pad_token_id": 0}
    )

    return batch


class TestTraceReplacementStepGRPO:
    """Test suite for trace replacement in step-GRPO mode."""

    def test_trace_replacement_basic(self):
        """Test basic trace replacement at trace-level."""
        # Create expert hashmap with tasks
        expert_hashmap = create_expert_hashmap_with_tasks(
            ["task_1", "task_3", "task_5", "task_7", "task_9"],
            num_steps=2
        )

        # Create batch with failed traces at indices 1, 3, 5, 7, 9
        batch = create_batch_with_failed_traces(
            num_traces=16,
            failed_indices=[1, 3, 5, 7, 9],
            steps_per_trace=3
        )

        # Create service and replace
        config = MockConfig()
        service = TraceReplacementService(expert_hashmap, config, None)

        num_replaced, num_failed = service.replace_failed_traces_with_experts(batch)

        # Verify replacement occurred
        assert num_replaced == 5, f"Expected 5 replaced, got {num_replaced}"
        assert num_failed == 5, f"Expected 5 failed, got {num_failed}"

        # Verify is_expert_trace marker is set
        assert "is_expert_trace" in batch.non_tensor_batch, "is_expert_trace marker not set"
        is_expert_trace = batch.non_tensor_batch["is_expert_trace"]

        # Verify markers are correct (traces 1, 3, 5, 7, 9 should be marked as expert)
        expected_markers = np.array([
            False, True, False, True, False, True, False, True,
            False, True, False, False, False, False, False, False
        ], dtype=bool)
        np.testing.assert_array_equal(is_expert_trace, expected_markers,
                                      "is_expert_trace markers incorrect")

        # Verify rewards were updated (all should be 1.0 now)
        expected_rewards = torch.ones(16)
        torch.testing.assert_close(batch.batch["rewards"], expected_rewards,
                                   msg="Rewards not updated correctly")

    def test_marker_propagation_to_step_level(self):
        """Test that is_expert_trace propagates to is_expert_step correctly."""
        # Create expert hashmap
        expert_hashmap = create_expert_hashmap_with_tasks(
            ["task_1", "task_5", "task_10"],
            num_steps=2
        )

        # Create batch with some failed traces
        batch = create_batch_with_failed_traces(
            num_traces=16,
            failed_indices=[1, 5, 10],
            steps_per_trace=3
        )

        # Replace traces
        config = MockConfig()
        service = TraceReplacementService(expert_hashmap, config, None)
        service.replace_failed_traces_with_experts(batch)

        # Verify trace-level marker
        assert "is_expert_trace" in batch.non_tensor_batch
        is_expert_trace = batch.non_tensor_batch["is_expert_trace"]
        expected_trace = np.array([
            False, True, False, False, False, True, False, False,
            False, False, True, False, False, False, False, False
        ], dtype=bool)
        np.testing.assert_array_equal(is_expert_trace, expected_trace)

        # Now flatten to step-level
        flat = prepare_stepwise_flat_batch(batch, config)

        # Verify step-level marker exists
        assert "is_expert_step" in flat.non_tensor_batch, "is_expert_step marker not propagated"

        is_expert_step = flat.non_tensor_batch["is_expert_step"]
        trace_index = flat.non_tensor_batch["trace_index"]

        # Verify is_expert_step matches is_expert_trace via trace_index
        for step_idx, trac_idx in enumerate(trace_index):
            expected = is_expert_trace[trac_idx]
            actual = is_expert_step[step_idx]
            assert expected == actual, \
                f"Step {step_idx} (trace {trac_idx}): expected {expected}, got {actual}"

    def test_markers_preserved_after_reordering(self):
        """Test that expert markers are preserved after balancing/reordering."""
        # Create expert hashmap
        expert_hashmap = create_expert_hashmap_with_tasks(
            ["task_2", "task_7", "task_12"],
            num_steps=2
        )

        # Create batch
        batch = create_batch_with_failed_traces(
            num_traces=16,
            failed_indices=[2, 7, 12],
            steps_per_trace=3
        )

        # Replace and flatten
        config = MockConfig()
        service = TraceReplacementService(expert_hashmap, config, None)
        service.replace_failed_traces_with_experts(batch)
        flat = prepare_stepwise_flat_batch(batch, config)

        # Save original markers
        orig_trace_index = flat.non_tensor_batch["trace_index"].copy()
        orig_is_expert_step = flat.non_tensor_batch["is_expert_step"].copy()

        # Simulate reordering (balancing)
        num_steps = len(orig_trace_index)
        reorder_idx = list(range(num_steps))
        np.random.shuffle(reorder_idx)  # Random shuffle

        # Reorder both arrays
        reordered_trace_index = orig_trace_index[reorder_idx]
        reordered_is_expert_step = orig_is_expert_step[reorder_idx]

        # Verify mapping is preserved
        for i in range(num_steps):
            trace_idx = reordered_trace_index[i]
            is_expert = reordered_is_expert_step[i]

            # Check against original batch
            expected_expert = batch.non_tensor_batch["is_expert_trace"][trace_idx]
            assert is_expert == expected_expert, \
                f"After reorder: step {i} (trace {trace_idx}): marker mismatch"

    def test_hashmap_filters_expert_traces(self):
        """Test that hashmap update correctly filters out expert traces."""
        # Create expert hashmap with initial tasks
        expert_hashmap = create_expert_hashmap_with_tasks(
            ["task_3", "task_7", "task_11"],
            num_steps=2
        )

        # Create batch with some failed traces that will be replaced
        batch = create_batch_with_failed_traces(
            num_traces=16,
            failed_indices=[3, 7, 11],
            steps_per_trace=2  # Use 2 steps to match expert
        )

        # Manually set eval_results: successful traces except the ones being replaced
        eval_results = torch.ones(16)
        eval_results[[3, 7, 11]] = 0.0  # Failed traces
        batch.batch["eval_results"] = eval_results

        # Replace traces
        config = MockConfig()
        service = TraceReplacementService(expert_hashmap, config, None)
        service.replace_failed_traces_with_experts(batch)

        # Flatten
        flat = prepare_stepwise_flat_batch(batch, config)

        # Create mock old_log_probs
        num_steps = len(flat.non_tensor_batch["trace_index"])
        old_log_probs = torch.randn(num_steps, 10)
        trace_index = torch.from_numpy(flat.non_tensor_batch["trace_index"])

        # Call hashmap update
        update_stats = service.update_expert_hashmap(
            batch=batch,
            trace_index=trace_index,
            global_step=0,
            old_log_probs=old_log_probs,
            entropy=None,
            strategy="shortest_step"
        )

        # Verify expert traces were skipped
        # task_3, task_7, task_11 are expert traces (should be filtered out)
        # The other 13 traces are successful on-policy traces
        assert update_stats["num_tasks_with_success"] == 13, \
            f"Expected 13 successful non-expert tasks, got {update_stats['num_tasks_with_success']}"

        # Verify expert traces were not re-added to hashmap
        # Only the 13 on-policy successful traces should be considered
        assert update_stats["num_new_tasks"] <= 13, \
            f"Expert traces should not create new hashmap entries, but got {update_stats['num_new_tasks']} new tasks"

    def test_full_pipeline_trace_replacement_to_metrics(self):
        """Integration test: trace replacement → flatten → reorder → metrics."""
        # Setup
        expert_hashmap = create_expert_hashmap_with_tasks(
            ["task_2", "task_5", "task_9", "task_13"],
            num_steps=2
        )
        batch = create_batch_with_failed_traces(
            num_traces=16,
            failed_indices=[2, 5, 9, 13],
            steps_per_trace=3
        )

        config = MockConfig()
        service = TraceReplacementService(expert_hashmap, config, None)

        # Step 1: Trace replacement (trace-level)
        num_replaced, num_failed = service.replace_failed_traces_with_experts(batch)
        assert num_replaced == 4
        assert "is_expert_trace" in batch.non_tensor_batch

        # Step 2: Flatten (trace → step level)
        flat = prepare_stepwise_flat_batch(batch, config)
        assert "is_expert_step" in flat.non_tensor_batch
        assert "trace_index" in flat.non_tensor_batch

        # Step 3: Simulate reordering (balancing)
        num_steps = len(flat.non_tensor_batch["trace_index"])
        reorder_idx = list(range(num_steps))
        np.random.shuffle(reorder_idx)

        reordered_trace_index = torch.from_numpy(flat.non_tensor_batch["trace_index"][reorder_idx])
        reordered_is_expert_step = flat.non_tensor_batch["is_expert_step"][reorder_idx]

        # Step 4: Verify we can correctly identify on-policy vs off-policy traces
        on_policy_steps = []
        off_policy_steps = []

        for step_idx in range(num_steps):
            if reordered_is_expert_step[step_idx]:
                off_policy_steps.append(step_idx)
            else:
                on_policy_steps.append(step_idx)

        # Should have 4 off-policy traces (task_2, task_5, task_9, task_13) × 2 steps each = 8 steps
        # (Note: expert traces have 2 steps, replaced into batch with 3-step traces)
        # Actually, trace replacement replaces the entire trace, so these 4 tasks
        # now have 2 steps each from expert hashmap

        # Let's count unique expert traces
        expert_trace_indices = [reordered_trace_index[i].item() for i in off_policy_steps]
        unique_expert_traces = len(set(expert_trace_indices))

        assert unique_expert_traces == 4, \
            f"Expected 4 unique expert traces, got {unique_expert_traces}"

        # Step 5: Verify hashmap update filters them correctly
        old_log_probs = torch.randn(num_steps, 10)

        update_stats = service.update_expert_hashmap(
            batch=batch,
            trace_index=reordered_trace_index,
            global_step=0,
            old_log_probs=old_log_probs,
            entropy=None,
            strategy="shortest_step"
        )

        # Expert traces (task_2, task_5, task_9, task_13) should be filtered out
        # Only on-policy successful traces (the other 12) should be considered
        # All non-expert traces have eval_result=1.0 (successful)
        assert update_stats["num_tasks_with_success"] == 12, \
            f"Expected 12 successful on-policy tasks, got {update_stats['num_tasks_with_success']}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
