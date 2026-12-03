#!/usr/bin/env python3
"""
Test that persistent_workers=False prevents solved tasks from appearing
in prefetched batches when using multi-worker DataLoader.
"""

import sys
import os
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SimpleTaskDataset(Dataset):
    """Simple dataset that can exclude tasks dynamically."""

    def __init__(self, num_tasks=100):
        self.all_task_ids = [f"task_{i:03d}" for i in range(num_tasks)]
        self.excluded_task_ids = set()

    def update_exclusions(self, excluded_ids):
        """Update excluded task IDs."""
        self.excluded_task_ids = set(excluded_ids)
        print(f"[Dataset] Excluded {len(excluded_ids)} tasks, {len(self.get_active_tasks())} active")

    def get_active_tasks(self):
        """Get list of non-excluded tasks."""
        return [tid for tid in self.all_task_ids if tid not in self.excluded_task_ids]

    def __len__(self):
        return len(self.get_active_tasks())

    def __getitem__(self, idx):
        active_tasks = self.get_active_tasks()
        if idx >= len(active_tasks):
            raise IndexError(f"Index {idx} out of range for {len(active_tasks)} active tasks")
        return {"task_id": active_tasks[idx]}


def collate_fn(batch):
    """Simple collate function."""
    return {"task_ids": [item["task_id"] for item in batch]}


def test_worker_prefetch_with_persistent_workers():
    """
    Test that with persistent_workers=True (old behavior),
    prefetched batches contain solved tasks.
    """
    print("\n" + "="*70)
    print("Test 1: persistent_workers=True (OLD BEHAVIOR - SHOULD FAIL)")
    print("="*70)

    dataset = SimpleTaskDataset(num_tasks=50)
    sampler = RandomSampler(dataset)

    # OLD BEHAVIOR: persistent_workers=True
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        sampler=sampler,
        num_workers=4,
        persistent_workers=True,  # Workers persist and prefetch
        collate_fn=collate_fn,
    )

    iterator = iter(dataloader)

    # Get first batch
    batch1 = next(iterator)
    print(f"Batch 1: {batch1['task_ids'][:3]}... ({len(batch1['task_ids'])} tasks)")

    # Mark some tasks as solved
    solved_tasks = set(batch1['task_ids'][:4])
    print(f"Marking as solved: {list(solved_tasks)[:3]}...")

    # Update dataset exclusions
    dataset.update_exclusions(solved_tasks)

    # Reset iterator (but workers are persistent, already prefetched)
    del iterator
    iterator = iter(dataloader)

    # Get next batch - with persistent workers, this might contain solved tasks
    batch2 = next(iterator)
    print(f"Batch 2: {batch2['task_ids'][:3]}... ({len(batch2['task_ids'])} tasks)")

    # Check for contamination
    solved_in_batch2 = [tid for tid in batch2['task_ids'] if tid in solved_tasks]
    if solved_in_batch2:
        print(f"❌ FAILED: Found {len(solved_in_batch2)} solved tasks in next batch: {solved_in_batch2}")
        print("   (This is expected with persistent_workers=True)")
        return False
    else:
        print(f"✓ PASSED: No solved tasks in next batch")
        return True


def test_worker_prefetch_without_persistent_workers():
    """
    Test that with persistent_workers=False (new fix),
    solved tasks don't appear in next batch.
    """
    print("\n" + "="*70)
    print("Test 2: persistent_workers=False (NEW FIX - SHOULD PASS)")
    print("="*70)

    dataset = SimpleTaskDataset(num_tasks=50)
    sampler = RandomSampler(dataset)

    # NEW FIX: persistent_workers=False
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        sampler=sampler,
        num_workers=4,
        persistent_workers=False,  # Workers recreated, no stale prefetch
        collate_fn=collate_fn,
    )

    solved_tasks_total = set()

    # Simulate multiple training steps
    for step in range(5):
        iterator = iter(dataloader)

        # Get batch
        batch = next(iterator)
        print(f"\nStep {step}: {batch['task_ids'][:3]}... ({len(batch['task_ids'])} tasks)")

        # Check for contamination
        contaminated = [tid for tid in batch['task_ids'] if tid in solved_tasks_total]
        if contaminated:
            print(f"❌ FAILED: Found {len(contaminated)} solved tasks: {contaminated}")
            return False

        # Mark some tasks as solved
        newly_solved = set(batch['task_ids'][:2])
        solved_tasks_total.update(newly_solved)
        print(f"  Marking as solved: {list(newly_solved)}")
        print(f"  Total solved: {len(solved_tasks_total)}")

        # Update dataset exclusions
        dataset.update_exclusions(solved_tasks_total)

        # Delete iterator (triggers worker cleanup with persistent_workers=False)
        del iterator

    print(f"\n✓ PASSED: No solved tasks reappeared across {step+1} steps")
    return True


def test_immediate_filtering():
    """
    Test that solved tasks are filtered IMMEDIATELY in the very next batch
    (not just eventually).
    """
    print("\n" + "="*70)
    print("Test 3: Immediate Filtering (CRITICAL TEST)")
    print("="*70)

    dataset = SimpleTaskDataset(num_tasks=20)

    # NEW FIX: persistent_workers=False
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,  # Deterministic for testing
        num_workers=2,
        persistent_workers=False,
        collate_fn=collate_fn,
    )

    # Get first batch
    iterator = iter(dataloader)
    batch1 = next(iterator)
    print(f"Batch 1: {batch1['task_ids']}")

    # Mark ALL tasks from batch 1 as solved
    solved_tasks = set(batch1['task_ids'])
    print(f"Marking ALL {len(solved_tasks)} tasks as solved")

    # Update exclusions
    dataset.update_exclusions(solved_tasks)

    # Force iterator recreation (like we do in train_manager)
    del iterator
    iterator = iter(dataloader)

    # Get next batch - MUST NOT contain any solved tasks
    batch2 = next(iterator)
    print(f"Batch 2: {batch2['task_ids']}")

    # Check contamination
    contaminated = [tid for tid in batch2['task_ids'] if tid in solved_tasks]
    if contaminated:
        print(f"❌ FAILED: Batch 2 contains solved tasks: {contaminated}")
        return False
    else:
        print(f"✓ PASSED: Batch 2 is clean (no solved tasks)")
        return True


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Testing DataLoader Worker Prefetch Fix")
    print("="*70)

    results = []

    # Test 1: Show the problem with persistent workers
    result1 = test_worker_prefetch_with_persistent_workers()
    results.append(("Persistent Workers (Old)", result1))

    # Test 2: Show the fix works across multiple steps
    result2 = test_worker_prefetch_without_persistent_workers()
    results.append(("Non-Persistent Workers (New)", result2))

    # Test 3: Critical test - immediate filtering
    result3 = test_immediate_filtering()
    results.append(("Immediate Filtering", result3))

    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")

    # Critical tests must pass
    critical_passed = result2 and result3
    if critical_passed:
        print("\n" + "="*70)
        print("✅ ALL CRITICAL TESTS PASSED - FIX VERIFIED")
        print("="*70)
        sys.exit(0)
    else:
        print("\n" + "="*70)
        print("❌ CRITICAL TESTS FAILED")
        print("="*70)
        sys.exit(1)
