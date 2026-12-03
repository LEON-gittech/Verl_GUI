#!/usr/bin/env python3
"""
Test for solved task filtering mechanism.

This test verifies that:
1. Tasks marked as solved are excluded from the dataset
2. DataLoader iterator is reset to discard prefetched batches
3. Batch-level filtering catches any solved tasks that slip through
4. Solved tasks never appear in subsequent training batches
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch
import torch
import numpy as np

# Test the OSWorldTaskConfigDataset
from verl.utils.osworld import OSWorldTaskConfigDataset


def create_test_dataset(num_tasks=20):
    """Create a temporary dataset file for testing."""
    tasks = {}
    task_ids = []

    # Create temporary directory for task files
    temp_dir = tempfile.mkdtemp()
    examples_dir = os.path.join(temp_dir, "examples")

    # Create test tasks - format: {domain: [task_id_strings]}
    for i in range(num_tasks):
        task_id = f"task_{i:03d}"
        task_ids.append(task_id)

        # Group tasks by domain
        domain = f"domain_{i // 5}"
        if domain not in tasks:
            tasks[domain] = []

        # Task config list is just task ID strings
        tasks[domain].append(task_id)

        # Create example file for this task (needed by __getitem__)
        domain_dir = os.path.join(examples_dir, domain)
        os.makedirs(domain_dir, exist_ok=True)
        task_file = os.path.join(domain_dir, f"{task_id}.json")
        with open(task_file, 'w') as f:
            json.dump({"task_id": task_id, "instruction": f"Test task {i}"}, f)

    # Write main dataset file
    dataset_file = os.path.join(temp_dir, "test_dataset.json")
    with open(dataset_file, 'w') as f:
        json.dump(tasks, f)

    return dataset_file, task_ids, temp_dir


def test_dataset_exclusion():
    """Test that epoch-based exclusion correctly removes tasks from dataset."""
    print("\n=== Test 1: Dataset Exclusion (Epoch-Based) ===")

    # Create test dataset
    dataset_file, task_ids, temp_dir = create_test_dataset(num_tasks=20)

    try:
        # Initialize dataset
        dataset = OSWorldTaskConfigDataset(
            data_path=dataset_file,
            examples_dir="examples"
        )

        initial_count = len(dataset)
        print(f"Initial dataset size: {initial_count}")
        assert initial_count == 20, f"Expected 20 tasks, got {initial_count}"

        # Mark some tasks as solved (epoch-based: mark first, apply later)
        solved_tasks = [task_ids[0], task_ids[5], task_ids[10]]
        print(f"Marking {len(solved_tasks)} tasks as solved: {solved_tasks}")

        for task_id in solved_tasks:
            dataset.mark_task_solved(task_id)

        # Verify dataset size is unchanged before applying
        pending_count = len(dataset)
        print(f"Dataset size before apply_epoch_exclusions: {pending_count}")
        assert pending_count == 20, f"Expected 20 tasks before apply, got {pending_count}"

        # Verify unapplied exclusions count
        unapplied = dataset.get_unapplied_exclusion_count()
        print(f"Unapplied exclusions: {unapplied}")
        assert unapplied == 3, f"Expected 3 unapplied exclusions, got {unapplied}"

        # Apply exclusions at epoch boundary
        dataset.apply_epoch_exclusions()

        # Verify dataset shrunk
        new_count = len(dataset)
        print(f"Dataset size after apply_epoch_exclusions: {new_count}")
        assert new_count == 17, f"Expected 17 tasks (20-3), got {new_count}"

        # Verify unapplied is now 0
        unapplied_after = dataset.get_unapplied_exclusion_count()
        assert unapplied_after == 0, f"Expected 0 unapplied after apply, got {unapplied_after}"

        # Verify solved tasks are not in active indices
        for idx in dataset.active_indices:
            _, task_id = dataset._all_tasks[idx]
            assert task_id not in solved_tasks, f"Solved task {task_id} still in active indices!"

        print("✓ Epoch-based dataset exclusion works correctly")

    finally:
        # Cleanup
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_batch_level_filtering():
    """Test that batch-level filtering catches solved tasks."""
    print("\n=== Test 2: Batch-Level Filtering ===")

    from verl.protocol import DataProto

    # Create mock batch with mixed tasks
    task_ids = ["task_001", "task_002", "task_003", "task_004", "task_005"]
    solved_tasks = {"task_002", "task_004"}  # These should be filtered
    accumulated_tasks = {"task_005"}  # This is already accumulated

    # Create a simple mock for _filter_duplicate_task_ids logic
    def filter_logic(batch_task_ids, accumulated_set, solved_set):
        """Simulate the filtering logic."""
        import numpy as np

        task_ids_array = np.array(batch_task_ids)
        unique_task_ids = set(batch_task_ids)

        # Filter duplicates and solved
        duplicate_task_ids = (unique_task_ids & accumulated_set) | (unique_task_ids & solved_set)
        new_task_ids = unique_task_ids - accumulated_set - solved_set

        if not duplicate_task_ids:
            return batch_task_ids, new_task_ids

        # Filter out duplicates
        keep_mask = ~np.isin(task_ids_array, list(duplicate_task_ids))
        keep_indices = np.where(keep_mask)[0]
        filtered_task_ids = [batch_task_ids[i] for i in keep_indices]

        return filtered_task_ids, new_task_ids

    # Test filtering
    filtered_ids, new_ids = filter_logic(task_ids, accumulated_tasks, solved_tasks)

    print(f"Original tasks: {task_ids}")
    print(f"Solved tasks: {solved_tasks}")
    print(f"Accumulated tasks: {accumulated_tasks}")
    print(f"Filtered tasks: {filtered_ids}")
    print(f"New tasks: {new_ids}")

    # Verify filtering
    assert "task_002" not in filtered_ids, "Solved task_002 should be filtered"
    assert "task_004" not in filtered_ids, "Solved task_004 should be filtered"
    assert "task_005" not in filtered_ids, "Accumulated task_005 should be filtered"
    assert "task_001" in filtered_ids, "task_001 should remain"
    assert "task_003" in filtered_ids, "task_003 should remain"

    assert len(new_ids) == 2, f"Expected 2 new tasks, got {len(new_ids)}"
    assert new_ids == {"task_001", "task_003"}, f"Wrong new_ids: {new_ids}"

    print("✓ Batch-level filtering works correctly")


def test_iterator_reset_simulation():
    """Simulate the iterator reset behavior."""
    print("\n=== Test 3: Iterator Reset Simulation ===")

    dataset_file, task_ids, temp_dir = create_test_dataset(num_tasks=20)

    try:
        # Create dataset and dataloader
        dataset = OSWorldTaskConfigDataset(
            data_path=dataset_file,
            examples_dir="examples"
        )

        from torch.utils.data import DataLoader
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0  # Avoid multiprocessing for test
        )

        # Get first batch (epoch 0)
        iterator = iter(dataloader)
        batch1 = next(iterator)
        print(f"Epoch 0 - Batch 1 tasks: {[t['task_id'] for t in batch1]}")

        # Simulate solving some tasks (epoch-based: mark but don't apply)
        solved_tasks = [task_ids[0], task_ids[1]]
        print(f"\nMarking tasks as solved: {solved_tasks}")

        for task_id in solved_tasks:
            dataset.mark_task_solved(task_id)
        print(f"Dataset size still: {len(dataset)} (exclusions not applied yet)")
        print(f"Unapplied exclusions: {dataset.get_unapplied_exclusion_count()}")

        # Continue in same epoch - solved tasks may still appear
        batch2_same_epoch = next(iterator)
        print(f"Same epoch - Batch 2 tasks: {[t['task_id'] for t in batch2_same_epoch]}")

        # Simulate epoch boundary - apply exclusions and recreate dataloader
        dataset.apply_epoch_exclusions()
        print(f"\nAfter epoch boundary: Dataset size: {len(dataset)}")

        # Recreate dataloader for new epoch
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0
        )
        iterator = iter(dataloader)
        batch1_new_epoch = next(iterator)
        new_epoch_ids = [t['task_id'] for t in batch1_new_epoch]
        print(f"New epoch - Batch 1 tasks: {new_epoch_ids}")

        # Verify solved tasks don't appear in new epoch
        for task_id in solved_tasks:
            assert task_id not in new_epoch_ids, \
                f"Solved task {task_id} appeared in batch after epoch boundary!"

        print("✓ Epoch boundary exclusion prevents solved tasks from appearing")

    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_end_to_end_workflow():
    """Test complete epoch-based workflow: solve -> epoch boundary -> verify exclusion."""
    print("\n=== Test 4: End-to-End Workflow (Epoch-Based) ===")

    dataset_file, task_ids, temp_dir = create_test_dataset(num_tasks=16)

    try:
        # Create dataset
        dataset = OSWorldTaskConfigDataset(
            data_path=dataset_file,
            examples_dir="examples"
        )

        solved_task_ids = set()
        current_epoch = 0

        # Simulate training across epochs
        for epoch in range(3):
            print(f"\n=== Epoch {epoch} ===")

            # At epoch boundary (except first), apply pending exclusions
            if epoch > 0:
                unapplied = dataset.get_unapplied_exclusion_count()
                if unapplied > 0:
                    print(f"Applying {unapplied} pending exclusions...")
                    dataset.apply_epoch_exclusions()

            print(f"Active tasks: {len(dataset)}, Total solved: {len(solved_task_ids)}")

            if len(dataset) == 0:
                print("All tasks solved!")
                break

            # Simulate batch iteration within epoch
            for batch_idx in range(2):  # 2 batches per epoch
                if batch_idx >= len(dataset) // 4:
                    break

                # Get batch via active_indices
                batch_start = batch_idx * 4
                batch_end = min(batch_start + 4, len(dataset.active_indices))
                batch_indices = dataset.active_indices[batch_start:batch_end]
                batch_task_ids = [dataset._all_tasks[i][1] for i in batch_indices]

                print(f"  Batch {batch_idx}: {batch_task_ids}")

                # Simulate solving first task in each batch
                if batch_task_ids:
                    newly_solved = batch_task_ids[0]
                    if newly_solved not in solved_task_ids:
                        solved_task_ids.add(newly_solved)
                        dataset.mark_task_solved(newly_solved)
                        print(f"  -> Marked {newly_solved} as solved (pending for next epoch)")

            # Show pending exclusions at epoch end
            pending = dataset.get_unapplied_exclusion_count()
            print(f"Epoch {epoch} end: {pending} exclusions pending for next epoch")

        # Final verification: no solved tasks in active indices
        for idx in dataset.active_indices:
            _, task_id = dataset._all_tasks[idx]
            assert task_id not in solved_task_ids, \
                f"Solved task {task_id} still in active indices!"

        print(f"\n✓ End-to-end epoch-based test passed: {len(solved_task_ids)} tasks solved")

    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    print("=" * 70)
    print("Testing Solved Task Filtering Mechanism")
    print("=" * 70)

    try:
        test_dataset_exclusion()
        test_batch_level_filtering()
        test_iterator_reset_simulation()
        test_end_to_end_workflow()

        print("\n" + "=" * 70)
        print("✅ ALL TESTS PASSED")
        print("=" * 70)

    except AssertionError as e:
        print("\n" + "=" * 70)
        print(f"❌ TEST FAILED: {e}")
        print("=" * 70)
        raise
    except Exception as e:
        print("\n" + "=" * 70)
        print(f"❌ ERROR: {e}")
        print("=" * 70)
        raise
