#!/usr/bin/env python3
"""
Test that reorder_flat_batch_to_original correctly restores chronological order.
"""

import sys
import os
import torch
import numpy as np
from tensordict import TensorDict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.protocol import DataProto
from verl.trainer.processing.stepwise_flatten import reorder_flat_batch_to_original


def test_reordering_simple():
    """Test basic reordering with shuffled steps."""
    print("\n" + "="*70)
    print("Test 1: Simple Reordering")
    print("="*70)

    # Create a flat batch with steps intentionally out of order
    # Original chronological order: trace 0 (steps 0,1,2), trace 1 (steps 0,1)
    # Shuffled order: trace 0 step 1, trace 1 step 0, trace 0 step 0, trace 1 step 1, trace 0 step 2

    trace_index = np.array([0, 1, 0, 1, 0])  # Which trace each step belongs to
    step_index = np.array([1, 0, 0, 1, 2])   # Step number within each trace

    # Create some dummy tensor data
    num_steps = 5
    seq_len = 10
    input_ids = torch.arange(num_steps * seq_len).reshape(num_steps, seq_len)

    flat = DataProto(
        batch=TensorDict({
            "input_ids": input_ids,
            "rewards": torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]),
        }, batch_size=[num_steps]),
        non_tensor_batch={
            "trace_index": trace_index,
            "step_index": step_index,
            "task_id": ["task_a", "task_b", "task_a", "task_b", "task_a"],
        },
        meta_info={"test": "data"}
    )

    print(f"Original (shuffled) order:")
    print(f"  trace_index: {trace_index.tolist()}")
    print(f"  step_index:  {step_index.tolist()}")
    print(f"  task_id:     {flat.non_tensor_batch['task_id']}")
    print(f"  rewards:     {flat.batch['rewards'].tolist()}")

    # Reorder to chronological
    reordered = reorder_flat_batch_to_original(flat)

    print(f"\nReordered (chronological) order:")
    print(f"  trace_index: {reordered.non_tensor_batch['trace_index'].tolist()}")
    print(f"  step_index:  {reordered.non_tensor_batch['step_index'].tolist()}")
    print(f"  task_id:     {reordered.non_tensor_batch['task_id']}")
    print(f"  rewards:     {reordered.batch['rewards'].tolist()}")

    # Verify chronological order
    expected_trace_index = [0, 0, 0, 1, 1]
    expected_step_index = [0, 1, 2, 0, 1]
    expected_task_id = ["task_a", "task_a", "task_a", "task_b", "task_b"]

    assert reordered.non_tensor_batch['trace_index'].tolist() == expected_trace_index, \
        f"Expected trace_index {expected_trace_index}, got {reordered.non_tensor_batch['trace_index'].tolist()}"
    assert reordered.non_tensor_batch['step_index'].tolist() == expected_step_index, \
        f"Expected step_index {expected_step_index}, got {reordered.non_tensor_batch['step_index'].tolist()}"
    assert reordered.non_tensor_batch['task_id'] == expected_task_id, \
        f"Expected task_id {expected_task_id}, got {reordered.non_tensor_batch['task_id']}"

    # Verify tensor data was reordered correctly
    # Original position 0 (trace 0, step 1) should move to position 1
    # Original position 1 (trace 1, step 0) should move to position 3
    # Original position 2 (trace 0, step 0) should move to position 0
    # Original position 3 (trace 1, step 1) should move to position 4
    # Original position 4 (trace 0, step 2) should move to position 2
    assert torch.equal(reordered.batch['input_ids'][0], input_ids[2]), "Position 0 mismatch"
    assert torch.equal(reordered.batch['input_ids'][1], input_ids[0]), "Position 1 mismatch"
    assert torch.equal(reordered.batch['input_ids'][2], input_ids[4]), "Position 2 mismatch"
    assert torch.equal(reordered.batch['input_ids'][3], input_ids[1]), "Position 3 mismatch"
    assert torch.equal(reordered.batch['input_ids'][4], input_ids[3]), "Position 4 mismatch"

    print("✓ PASSED: Reordering produces correct chronological order")
    return True


def test_reordering_with_multiple_traces():
    """Test reordering with multiple traces of varying lengths."""
    print("\n" + "="*70)
    print("Test 2: Multiple Traces with Varying Lengths")
    print("="*70)

    # 3 traces with different lengths
    # Trace 0: 3 steps (0, 1, 2)
    # Trace 1: 2 steps (0, 1)
    # Trace 2: 4 steps (0, 1, 2, 3)
    # Total: 9 steps

    # Shuffle them: T0S1, T2S0, T1S0, T0S2, T2S2, T1S1, T0S0, T2S3, T2S1
    trace_index = np.array([0, 2, 1, 0, 2, 1, 0, 2, 2])
    step_index = np.array([1, 0, 0, 2, 2, 1, 0, 3, 1])

    flat = DataProto(
        batch=TensorDict({
            "input_ids": torch.arange(9),
        }, batch_size=[9]),
        non_tensor_batch={
            "trace_index": trace_index,
            "step_index": step_index,
        },
        meta_info={}
    )

    print(f"Original (shuffled) order:")
    print(f"  trace_index: {trace_index.tolist()}")
    print(f"  step_index:  {step_index.tolist()}")

    reordered = reorder_flat_batch_to_original(flat)

    print(f"\nReordered (chronological) order:")
    print(f"  trace_index: {reordered.non_tensor_batch['trace_index'].tolist()}")
    print(f"  step_index:  {reordered.non_tensor_batch['step_index'].tolist()}")

    # Expected chronological order:
    # T0: 0,1,2 -> T1: 0,1 -> T2: 0,1,2,3
    expected_trace_index = [0, 0, 0, 1, 1, 2, 2, 2, 2]
    expected_step_index = [0, 1, 2, 0, 1, 0, 1, 2, 3]

    assert reordered.non_tensor_batch['trace_index'].tolist() == expected_trace_index, \
        f"Expected trace_index {expected_trace_index}, got {reordered.non_tensor_batch['trace_index'].tolist()}"
    assert reordered.non_tensor_batch['step_index'].tolist() == expected_step_index, \
        f"Expected step_index {expected_step_index}, got {reordered.non_tensor_batch['step_index'].tolist()}"

    print("✓ PASSED: Multiple traces reordered correctly")
    return True


def test_already_ordered():
    """Test that already chronologically ordered batch remains unchanged."""
    print("\n" + "="*70)
    print("Test 3: Already Chronologically Ordered")
    print("="*70)

    trace_index = np.array([0, 0, 1, 1, 1])
    step_index = np.array([0, 1, 0, 1, 2])

    flat = DataProto(
        batch=TensorDict({
            "input_ids": torch.arange(5),
            "rewards": torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
        }, batch_size=[5]),
        non_tensor_batch={
            "trace_index": trace_index,
            "step_index": step_index,
        },
        meta_info={}
    )

    print(f"Original order (already chronological):")
    print(f"  trace_index: {trace_index.tolist()}")
    print(f"  step_index:  {step_index.tolist()}")

    reordered = reorder_flat_batch_to_original(flat)

    print(f"\nReordered order (should be identical):")
    print(f"  trace_index: {reordered.non_tensor_batch['trace_index'].tolist()}")
    print(f"  step_index:  {reordered.non_tensor_batch['step_index'].tolist()}")

    # Should be unchanged
    assert reordered.non_tensor_batch['trace_index'].tolist() == trace_index.tolist()
    assert reordered.non_tensor_batch['step_index'].tolist() == step_index.tolist()
    assert torch.equal(reordered.batch['input_ids'], flat.batch['input_ids'])
    assert torch.equal(reordered.batch['rewards'], flat.batch['rewards'])

    print("✓ PASSED: Already ordered batch remains unchanged")
    return True


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Testing Flat Batch Reordering")
    print("="*70)

    results = []

    results.append(("Simple Reordering", test_reordering_simple()))
    results.append(("Multiple Traces", test_reordering_with_multiple_traces()))
    results.append(("Already Ordered", test_already_ordered()))

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")

    if all(passed for _, passed in results):
        print("\n" + "="*70)
        print("✅ ALL TESTS PASSED - REORDERING WORKS CORRECTLY")
        print("="*70)
        sys.exit(0)
    else:
        print("\n" + "="*70)
        print("❌ SOME TESTS FAILED")
        print("="*70)
        sys.exit(1)
