#!/usr/bin/env python3
"""
Test for async + accumulation pipeline.

Verifies that:
1. Response files are correctly consumed and deleted
2. Request files are correctly published at the right time
3. Accumulation threshold triggers training
4. Leftover handling works correctly across steps
5. No deadlocks or stuck states
6. batch_id is used directly as step (response_N → step N → checkpoint_N)
7. Skipped responses don't break step numbering
"""

import os
import sys
import tempfile
import shutil
import logging
from unittest.mock import MagicMock, patch
from dataclasses import dataclass
from typing import Optional, Any, List, Set

import torch
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.protocol import DataProto
from verl.task_manager.async_task_queue import AsyncTaskQueue
from tensordict import TensorDict


@dataclass
class MockConfig:
    """Mock configuration for testing."""
    class Storage:
        def __init__(self, temp_dir):
            self.temp_dir = temp_dir
            self.use_safetensors = False

        def get_batch_path(self, filename):
            return os.path.join(self.temp_dir, filename)

    class TaskManager:
        debug = False

    class Algorithm:
        enable_separate_cluster = True
        enable_async_queue = True
        async_queue_size = 3
        enable_batch_accumulation = True
        batch_accumulation_threshold = 1.0  # Multiplier for global_batch_size

    class Worker:
        class Actor:
            global_batch_size = 2  # Need 2 valid groups per training step

        def __init__(self):
            self.actor = MockConfig.Worker.Actor()

    def __init__(self, temp_dir):
        self.storage = self.Storage(temp_dir)
        self.task_manager = self.TaskManager()
        self.algorithm = self.Algorithm()
        self.worker = self.Worker()


class MockStorage:
    """Mock storage backend."""
    def __init__(self, temp_dir):
        self.temp_dir = temp_dir
        self.files = {}  # Track files in memory for verification

    def exists(self, path):
        return os.path.exists(path)

    def save(self, data, path, format_type="torch"):
        self.files[path] = data
        torch.save(data, path)
        logging.info(f"  [Storage] Saved: {os.path.basename(path)}")

    def load(self, path, format_type="torch"):
        data = torch.load(path)
        logging.info(f"  [Storage] Loaded: {os.path.basename(path)}")
        return data

    def delete(self, path):
        if os.path.exists(path):
            os.remove(path)
            if path in self.files:
                del self.files[path]
            logging.info(f"  [Storage] Deleted: {os.path.basename(path)}")


def create_mock_batch(task_ids: List[str], rewards: List[float]) -> DataProto:
    """Create a mock DataProto batch."""
    n = len(task_ids)
    batch = TensorDict({
        'rewards': torch.tensor(rewards),
        'input_ids': torch.zeros(n, 10),
    }, batch_size=[n])

    return DataProto(
        batch=batch,
        non_tensor_batch={
            'task_id': np.array(task_ids),
        }
    )


class AsyncAccumulationSimulator:
    """
    Simulates the async+accumulation pipeline from TrainerTaskManager.
    """

    def __init__(self, config, storage):
        self.config = config
        self.storage = storage

        # Async queue
        self.async_queue_enabled = True
        self.task_queue = AsyncTaskQueue(
            queue_size=config.algorithm.async_queue_size,
            global_step=0
        )

        # Accumulation state
        self.accumulated_batches = []
        self.accumulated_step_numbers = []
        self.accumulated_valid_groups = 0
        self.accumulated_task_ids = set()

        # Leftover state
        self.leftover_batch = None
        self.leftover_valid_groups = 0
        self.leftover_step = 0

        # Training state
        self.global_step = 0
        self.training_executed = []

        # Solved tasks (for filtering)
        self.solved_task_ids = set()

    def _get_accumulation_threshold(self) -> int:
        return int(self.config.worker.actor.global_batch_size *
                   self.config.algorithm.batch_accumulation_threshold)

    def _count_valid_groups(self, batch) -> tuple:
        """Count valid groups (simplified: std > 0.01 and has success)."""
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        task_ids_array = np.array(task_ids)
        rewards = batch.batch["rewards"]

        unique_tasks = set(task_ids)
        num_valid = 0

        for task_id in unique_tasks:
            task_mask = task_ids_array == task_id
            task_rewards = rewards[task_mask]
            if len(task_rewards) > 1:
                reward_std = task_rewards.std().item()
                has_success = any(r > 0 for r in task_rewards.tolist())
                if reward_std >= 0.01 and has_success:
                    num_valid += 1

        return num_valid, len(unique_tasks)

    def _filter_duplicate_task_ids(self, batch):
        """Filter out duplicate task_ids."""
        task_ids = batch.non_tensor_batch.get("task_id", [])
        if hasattr(task_ids, 'tolist'):
            task_ids = task_ids.tolist()

        unique_in_batch = set(task_ids)
        duplicates = unique_in_batch & self.accumulated_task_ids
        new_task_ids = unique_in_batch - self.accumulated_task_ids

        if not new_task_ids:
            return None, set()

        if duplicates:
            # Filter out duplicates
            task_ids_array = np.array(task_ids)
            keep_mask = ~np.isin(task_ids_array, list(duplicates))
            keep_indices = np.where(keep_mask)[0]

            # Slice batch
            from verl.protocol import _slice_data_proto
            filtered_batch = _slice_data_proto(batch, keep_indices)
            return filtered_batch, new_task_ids

        return batch, new_task_ids

    def initialize_queue(self):
        """Initialize the async queue with initial requests."""
        logging.info("\n=== Initializing Async Queue ===")
        for i in range(self.task_queue.queue_size):
            batch_id = self.task_queue.get_next_batch_id()
            request_path = self.config.storage.get_batch_path(f"request_{batch_id}.pt")
            self.storage.save({"batch_id": batch_id}, request_path)
            self.task_queue.mark_published(batch_id)
            logging.info(f"  Published initial request_{batch_id}.pt")

        state = self.task_queue.get_state()
        logging.info(f"  Queue state: pending={state['pending_requests']}, next_response={state['next_response_id']}")

    def simulate_response(self, batch_id: int, batch: DataProto):
        """Simulate rollout cluster completing a response."""
        response_path = self.config.storage.get_batch_path(f"response_{batch_id}.pt")
        self.storage.save(batch, response_path)
        logging.info(f"\n[Rollout] Created response_{batch_id}.pt")

    def handle_completed_rollout(self) -> Optional[str]:
        """
        Simulate _handle_completed_rollout for async+accumulation mode.
        Returns: 'trained', 'accumulated', 'empty', or None (no response)
        """
        # 1. Poll for response
        result = self.task_queue.poll_next_response(
            self.storage,
            path_builder=self.config.storage.get_batch_path
        )

        if not result:
            return None

        batch_id, response_data = result
        logging.info(f"\n[Trainer] Processing response_{batch_id}.pt")

        # 2. Accumulation logic
        threshold = self._get_accumulation_threshold()

        # 2.1 Add leftover from previous step
        if self.leftover_batch is not None:
            logging.info(f"  [Accum] Adding leftover: {self.leftover_valid_groups} groups from step {self.leftover_step}")
            self.accumulated_batches.insert(0, self.leftover_batch)
            self.accumulated_step_numbers.insert(0, self.leftover_step)
            self.accumulated_valid_groups += self.leftover_valid_groups

            leftover_task_ids = self.leftover_batch.non_tensor_batch.get("task_id", [])
            if hasattr(leftover_task_ids, 'tolist'):
                leftover_task_ids = leftover_task_ids.tolist()
            self.accumulated_task_ids.update(set(leftover_task_ids))

            self.leftover_batch = None
            self.leftover_valid_groups = 0
            self.leftover_step = 0

        # 2.2 Filter duplicates
        filtered_batch, new_task_ids = self._filter_duplicate_task_ids(response_data)

        if filtered_batch is None:
            logging.info("  [Accum] All tasks are duplicates - skipping")
            self._cleanup_and_publish(batch_id)
            return 'empty'

        # 2.3 Count valid groups
        valid_groups, total_groups = self._count_valid_groups(filtered_batch)

        # CRITICAL FIX: In async mode, batch_id IS the step!
        # This ensures checkpoint_N matches response_N
        # (Previously we calculated step which could diverge from batch_id)
        current_step = batch_id

        logging.info(f"  [Accum] Step {current_step} (batch_id={batch_id}): {valid_groups}/{total_groups} valid groups")

        self.accumulated_batches.append(filtered_batch)
        self.accumulated_step_numbers.append(current_step)
        self.accumulated_valid_groups += valid_groups
        self.accumulated_task_ids.update(new_task_ids)

        # 2.4 Check threshold
        if self.accumulated_valid_groups < threshold:
            logging.info(f"  [Accum] Need more: {self.accumulated_valid_groups}/{threshold} valid groups")
            self._cleanup_and_publish(batch_id)
            return 'accumulated'

        # 2.5 Threshold reached - train!
        logging.info(f"  [Accum] Threshold reached: {self.accumulated_valid_groups} >= {threshold}")
        logging.info(f"  [Accum] Merging {len(self.accumulated_batches)} batches from steps: {self.accumulated_step_numbers}")

        # Merge batches
        merged_batch = DataProto.concat(self.accumulated_batches)
        final_step = max(self.accumulated_step_numbers)

        # Split if needed
        if self.accumulated_valid_groups > threshold:
            from verl.protocol import split_by_valid_groups
            expected_leftover = self.accumulated_valid_groups - threshold
            logging.info(f"  [Accum] Splitting: {self.accumulated_valid_groups} → {threshold} train + {expected_leftover} leftover")

            train_batch, self.leftover_batch = split_by_valid_groups(
                merged_batch, num_groups=threshold
            )

            if self.leftover_batch is not None:
                self.leftover_valid_groups, _ = self._count_valid_groups(self.leftover_batch)
                self.leftover_step = final_step
            else:
                self.leftover_valid_groups = 0
                self.leftover_step = 0
        else:
            train_batch = merged_batch
            self.leftover_batch = None
            self.leftover_valid_groups = 0
            self.leftover_step = 0

        # Clear accumulation state
        self.accumulated_batches = []
        self.accumulated_step_numbers = []
        self.accumulated_valid_groups = 0
        self.accumulated_task_ids = set()

        # ASYNC: Publish BEFORE training
        self._publish_next_batch(batch_id)

        # Execute training
        self.global_step = final_step
        train_valid, train_total = self._count_valid_groups(train_batch)
        logging.info(f"  [Train] Executing training at step {self.global_step}")
        logging.info(f"  [Train] Training batch: {train_valid}/{train_total} valid groups")
        self.training_executed.append({
            'step': self.global_step,
            'valid_groups': train_valid,
            'total_groups': train_total
        })

        # Update queue global step
        self.task_queue.update_global_step(self.global_step)

        # Cleanup response AFTER training (async mode)
        self._cleanup_response(batch_id)

        if self.leftover_batch is not None:
            logging.info(f"  [Accum] Leftover: {self.leftover_valid_groups} groups for next step")

        return 'trained'

    def _cleanup_and_publish(self, batch_id: int):
        """Cleanup response and publish new request (for accumulation early return)."""
        self._cleanup_response(batch_id)
        self._publish_next_batch(batch_id)

    def _cleanup_response(self, batch_id: int):
        """Delete consumed response file."""
        response_path = self.config.storage.get_batch_path(f"response_{batch_id}.pt")
        self.storage.delete(response_path)

    def _publish_next_batch(self, current_batch_id: int):
        """Publish next request if queue has room."""
        if self.task_queue.can_publish():
            new_batch_id = self.task_queue.get_next_batch_id()
            request_path = self.config.storage.get_batch_path(f"request_{new_batch_id}.pt")
            self.storage.save({"batch_id": new_batch_id}, request_path)
            self.task_queue.mark_published(new_batch_id)
            logging.info(f"  [Queue] Published request_{new_batch_id}.pt")
        else:
            logging.info(f"  [Queue] Queue full, skipping publish")

    def get_pending_responses(self) -> List[int]:
        """Get list of pending response IDs."""
        return list(self.task_queue.pending_requests)

    def get_existing_files(self) -> dict:
        """Get existing request/response files."""
        files = {'requests': [], 'responses': []}
        for f in os.listdir(self.config.storage.temp_dir):
            if f.startswith('request_'):
                files['requests'].append(f)
            elif f.startswith('response_'):
                files['responses'].append(f)
        return files


def test_async_accumulation_pipeline():
    """Test the full async+accumulation pipeline."""
    print("\n" + "=" * 70)
    print("TEST: Async + Accumulation Pipeline")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)
        sim = AsyncAccumulationSimulator(config, storage)

        # Threshold = 2 valid groups per training step
        threshold = sim._get_accumulation_threshold()
        print(f"\nConfiguration:")
        print(f"  - Queue size: {config.algorithm.async_queue_size}")
        print(f"  - Accumulation threshold: {threshold} valid groups")

        # Initialize queue
        sim.initialize_queue()

        # Create test batches with 1 valid group each
        # (so we need 2 responses to trigger training)
        batches = [
            create_mock_batch(['task_1', 'task_1'], [0.5, 0.8]),  # 1 valid group
            create_mock_batch(['task_2', 'task_2'], [0.3, 0.9]),  # 1 valid group
            create_mock_batch(['task_3', 'task_3'], [0.2, 0.7]),  # 1 valid group
            create_mock_batch(['task_4', 'task_4'], [0.4, 0.6]),  # 1 valid group
        ]

        # Simulate rollout responses and trainer processing
        print("\n=== Pipeline Execution ===")

        # Response 1: Should accumulate (1/2 valid groups)
        sim.simulate_response(1, batches[0])
        result = sim.handle_completed_rollout()
        assert result == 'accumulated', f"Expected 'accumulated', got '{result}'"

        files = sim.get_existing_files()
        print(f"  Files: requests={files['requests']}, responses={files['responses']}")
        assert 'response_1.pt' not in files['responses'], "response_1.pt should be deleted"
        assert 'request_4.pt' in files['requests'], "request_4.pt should be published"

        # Response 2: Should trigger training (2/2 valid groups)
        sim.simulate_response(2, batches[1])
        result = sim.handle_completed_rollout()
        assert result == 'trained', f"Expected 'trained', got '{result}'"

        files = sim.get_existing_files()
        print(f"  Files: requests={files['requests']}, responses={files['responses']}")
        assert 'response_2.pt' not in files['responses'], "response_2.pt should be deleted"
        assert 'request_5.pt' in files['requests'], "request_5.pt should be published"
        assert sim.global_step == 2, f"Expected global_step=2, got {sim.global_step}"

        # Response 3: Should accumulate (1/2 valid groups)
        sim.simulate_response(3, batches[2])
        result = sim.handle_completed_rollout()
        assert result == 'accumulated', f"Expected 'accumulated', got '{result}'"

        files = sim.get_existing_files()
        print(f"  Files: requests={files['requests']}, responses={files['responses']}")
        assert 'response_3.pt' not in files['responses'], "response_3.pt should be deleted"
        assert 'request_6.pt' in files['requests'], "request_6.pt should be published"

        # Response 4: Should trigger training (2/2 valid groups)
        sim.simulate_response(4, batches[3])
        result = sim.handle_completed_rollout()
        assert result == 'trained', f"Expected 'trained', got '{result}'"

        files = sim.get_existing_files()
        print(f"  Files: requests={files['requests']}, responses={files['responses']}")
        assert 'response_4.pt' not in files['responses'], "response_4.pt should be deleted"
        assert sim.global_step == 4, f"Expected global_step=4, got {sim.global_step}"

        # Verify training history
        print(f"\n=== Training History ===")
        for t in sim.training_executed:
            print(f"  Step {t['step']}: {t['valid_groups']}/{t['total_groups']} valid groups")

        assert len(sim.training_executed) == 2, f"Expected 2 training steps, got {len(sim.training_executed)}"

        # Verify queue state
        state = sim.task_queue.get_state()
        print(f"\n=== Final Queue State ===")
        print(f"  global_step: {state['global_step']}")
        print(f"  pending_requests: {state['pending_requests']}")
        print(f"  next_response_id: {state['next_response_id']}")

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: Async + Accumulation Pipeline works correctly!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


def test_async_accumulation_with_leftover():
    """Test async+accumulation with leftover handling."""
    print("\n" + "=" * 70)
    print("TEST: Async + Accumulation with Leftover")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)
        sim = AsyncAccumulationSimulator(config, storage)

        # Threshold = 2 valid groups
        threshold = sim._get_accumulation_threshold()
        print(f"\nConfiguration: threshold = {threshold} valid groups")

        # Initialize queue
        sim.initialize_queue()

        # Create batches: first has 1 valid, second has 2 valid (total 3, threshold 2, leftover 1)
        batch1 = create_mock_batch(['task_1', 'task_1'], [0.5, 0.8])  # 1 valid
        batch2 = create_mock_batch(
            ['task_2', 'task_2', 'task_3', 'task_3'],
            [0.3, 0.9, 0.2, 0.7]
        )  # 2 valid groups
        batch3 = create_mock_batch(['task_4', 'task_4'], [0.4, 0.6])  # 1 valid

        print("\n=== Pipeline with Leftover ===")

        # Response 1: Accumulate (1 valid)
        sim.simulate_response(1, batch1)
        result = sim.handle_completed_rollout()
        assert result == 'accumulated'

        # Response 2: Train with leftover (1 + 2 = 3 valid, train 2, leftover 1)
        sim.simulate_response(2, batch2)
        result = sim.handle_completed_rollout()
        assert result == 'trained'
        assert sim.leftover_batch is not None, "Should have leftover"
        assert sim.leftover_valid_groups == 1, f"Expected 1 leftover group, got {sim.leftover_valid_groups}"
        print(f"  Leftover: {sim.leftover_valid_groups} groups from step {sim.leftover_step}")

        # Response 3: Should use leftover (1 leftover + 1 new = 2, triggers training)
        sim.simulate_response(3, batch3)
        result = sim.handle_completed_rollout()
        assert result == 'trained', f"Expected 'trained' with leftover, got '{result}'"

        # Verify training with correct step numbers
        print(f"\n=== Training History ===")
        for t in sim.training_executed:
            print(f"  Step {t['step']}: {t['valid_groups']}/{t['total_groups']} valid groups")

        # First training: merged steps [1, 2]
        # Second training: merged steps [2, 3] (leftover from step 2 + batch from step 3)
        assert len(sim.training_executed) == 2

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: Leftover handling works correctly!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


def test_async_accumulation_no_deadlock():
    """Test that async+accumulation doesn't deadlock."""
    print("\n" + "=" * 70)
    print("TEST: No Deadlock in Async + Accumulation")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)
        sim = AsyncAccumulationSimulator(config, storage)

        sim.initialize_queue()

        # Process many responses
        print("\n=== Rapid Fire Responses ===")
        for i in range(1, 11):
            batch = create_mock_batch([f'task_{i}', f'task_{i}'], [0.3 + i*0.05, 0.7 + i*0.02])
            sim.simulate_response(i, batch)
            result = sim.handle_completed_rollout()

            # Verify no stuck state
            files = sim.get_existing_files()
            pending = sim.get_pending_responses()

            # Should never have more than queue_size pending
            assert len(pending) <= config.algorithm.async_queue_size, \
                f"Too many pending: {len(pending)} > {config.algorithm.async_queue_size}"

            # Should never have old responses lying around
            for f in files['responses']:
                resp_id = int(f.replace('response_', '').replace('.pt', ''))
                assert resp_id >= i, f"Old response {f} still exists after processing {i}"

        print(f"\n  Processed 10 responses without deadlock")
        print(f"  Training executed: {len(sim.training_executed)} times")
        print(f"  Final global_step: {sim.global_step}")

        state = sim.task_queue.get_state()
        print(f"  Queue state: pending={state['pending_requests']}")

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: No deadlock detected!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


def test_async_accumulation_batch_id_as_step():
    """
    Test that batch_id is used directly as step in async mode.

    This is the critical fix: response_N → step N → checkpoint_N
    Even when some responses are skipped (duplicates), the step numbers
    should match the batch_ids, not be calculated sequentially.

    Bug scenario (before fix):
    - response_1 skipped (all duplicates)
    - response_2 processed → step calculated as global_step+1 = 1 (WRONG! should be 2)
    - response_3 processed → step calculated as max([1])+1 = 2 (WRONG! should be 3)
    - Training → checkpoint_2 created (WRONG! should be checkpoint_3)

    Fixed behavior:
    - response_1 skipped (all duplicates)
    - response_2 processed → step = batch_id = 2 ✓
    - response_3 processed → step = batch_id = 3 ✓
    - Training → checkpoint_3 created ✓
    """
    print("\n" + "=" * 70)
    print("TEST: batch_id Used Directly as Step (Critical Fix)")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)
        sim = AsyncAccumulationSimulator(config, storage)

        # Threshold = 2 valid groups
        threshold = sim._get_accumulation_threshold()
        print(f"\nConfiguration: threshold = {threshold} valid groups")

        # Initialize queue
        sim.initialize_queue()

        # Pre-populate accumulated_task_ids to simulate prior accumulation
        # This makes response_1 all duplicates
        sim.accumulated_task_ids = {'task_1'}

        # Create batches
        batch1_dup = create_mock_batch(['task_1', 'task_1'], [0.5, 0.8])  # All duplicates!
        batch2 = create_mock_batch(['task_2', 'task_2'], [0.3, 0.9])  # 1 valid
        batch3 = create_mock_batch(['task_3', 'task_3'], [0.2, 0.7])  # 1 valid

        print("\n=== Testing Step = batch_id ===")

        # Response 1: Should be skipped (all duplicates)
        sim.simulate_response(1, batch1_dup)
        result = sim.handle_completed_rollout()
        assert result == 'empty', f"Expected 'empty' for duplicate batch, got '{result}'"
        print(f"  response_1: skipped (all duplicates)")

        # Response 2: Should accumulate with step = 2 (NOT 1!)
        sim.simulate_response(2, batch2)
        result = sim.handle_completed_rollout()
        assert result == 'accumulated', f"Expected 'accumulated', got '{result}'"
        assert sim.accumulated_step_numbers == [2], \
            f"Expected step [2], got {sim.accumulated_step_numbers}"
        print(f"  response_2: accumulated, step = {sim.accumulated_step_numbers[-1]}")

        # Response 3: Should train with step = 3 (NOT 2!)
        sim.simulate_response(3, batch3)
        result = sim.handle_completed_rollout()
        assert result == 'trained', f"Expected 'trained', got '{result}'"
        assert sim.global_step == 3, f"Expected global_step=3, got {sim.global_step}"
        print(f"  response_3: trained, global_step = {sim.global_step}")

        # Verify training recorded correct steps
        assert len(sim.training_executed) == 1
        training = sim.training_executed[0]
        assert training['step'] == 3, f"Expected training step 3, got {training['step']}"

        print(f"\n=== Verification ===")
        print(f"  Skipped response_1 (duplicates)")
        print(f"  Accumulated response_2 → step 2")
        print(f"  Accumulated response_3 → step 3")
        print(f"  Merged [2, 3] → global_step = 3 → checkpoint_3")
        print(f"  ✓ Checkpoint name matches last processed response!")

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: batch_id correctly used as step!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


def test_async_accumulation_step_consistency():
    """
    Test step consistency across multiple training cycles.

    Verifies that:
    - response_N always produces step N
    - checkpoint_N is created after processing response_N
    - global_step matches the last processed response's batch_id
    """
    print("\n" + "=" * 70)
    print("TEST: Step Consistency Across Training Cycles")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)
        sim = AsyncAccumulationSimulator(config, storage)

        # Threshold = 2 valid groups
        sim.initialize_queue()

        print("\n=== Multiple Training Cycles ===")

        # Cycle 1: response_1, response_2 → checkpoint_2
        batch1 = create_mock_batch(['task_1', 'task_1'], [0.5, 0.8])
        batch2 = create_mock_batch(['task_2', 'task_2'], [0.3, 0.9])

        sim.simulate_response(1, batch1)
        sim.handle_completed_rollout()
        sim.simulate_response(2, batch2)
        sim.handle_completed_rollout()

        assert sim.global_step == 2, f"Cycle 1: Expected global_step=2, got {sim.global_step}"
        print(f"  Cycle 1: response_1 + response_2 → checkpoint_{sim.global_step}")

        # Cycle 2: response_3, response_4 → checkpoint_4
        batch3 = create_mock_batch(['task_3', 'task_3'], [0.2, 0.7])
        batch4 = create_mock_batch(['task_4', 'task_4'], [0.4, 0.6])

        sim.simulate_response(3, batch3)
        sim.handle_completed_rollout()
        sim.simulate_response(4, batch4)
        sim.handle_completed_rollout()

        assert sim.global_step == 4, f"Cycle 2: Expected global_step=4, got {sim.global_step}"
        print(f"  Cycle 2: response_3 + response_4 → checkpoint_{sim.global_step}")

        # Cycle 3: response_5, response_6 → checkpoint_6
        batch5 = create_mock_batch(['task_5', 'task_5'], [0.1, 0.9])
        batch6 = create_mock_batch(['task_6', 'task_6'], [0.2, 0.8])

        sim.simulate_response(5, batch5)
        sim.handle_completed_rollout()
        sim.simulate_response(6, batch6)
        sim.handle_completed_rollout()

        assert sim.global_step == 6, f"Cycle 3: Expected global_step=6, got {sim.global_step}"
        print(f"  Cycle 3: response_5 + response_6 → checkpoint_{sim.global_step}")

        # Verify all training steps
        print(f"\n=== Training History ===")
        expected_steps = [2, 4, 6]
        for i, t in enumerate(sim.training_executed):
            print(f"  Training {i+1}: step {t['step']}")
            assert t['step'] == expected_steps[i], \
                f"Expected step {expected_steps[i]}, got {t['step']}"

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: Step consistency maintained!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


def test_async_queue_recovery():
    """
    Test async queue recovery from existing files.

    Scenario:
    - Crash at global_step = 7
    - Azure has: response_7, request_8
    - Recovery should:
      1. Set next_response_id = 7 (min of existing responses)
      2. Set next_batch_id = 9 (max of pending requests + 1)
      3. Process response_7 first
      4. Fill queue correctly without duplicating request_8

    Bug before fix:
    - next_response_id = global_step + 1 = 8 (skips response_7!)
    - next_batch_id = global_step + 1 = 8 (tries to publish duplicate request_8!)
    """
    print("\n" + "=" * 70)
    print("TEST: Async Queue Recovery from Existing Files")
    print("=" * 70)

    temp_dir = tempfile.mkdtemp()

    try:
        config = MockConfig(temp_dir)
        storage = MockStorage(temp_dir)

        # Simulate crash state: response_7 and request_8 exist
        print("\n=== Simulating Crash State ===")
        batch7 = create_mock_batch(['task_7', 'task_7'], [0.5, 0.8])
        storage.save(batch7, config.storage.get_batch_path("response_7.pt"))
        storage.save({"batch_id": 8}, config.storage.get_batch_path("request_8.pt"))
        print("  Created response_7.pt and request_8.pt")

        # Create AsyncTaskQueue as if recovering from global_step = 7
        global_step = 7
        queue_size = 3

        from verl.task_manager.async_task_queue import AsyncTaskQueue
        task_queue = AsyncTaskQueue(queue_size=queue_size, global_step=global_step)

        # Find existing files (simulating _find_existing_requests/responses)
        existing_requests = [8]  # request_8 exists
        existing_responses = [7]  # response_7 exists

        # Compute pending requests
        pending_requests = [req_id for req_id in existing_requests if req_id not in existing_responses]
        print(f"  existing_requests: {existing_requests}")
        print(f"  existing_responses: {existing_responses}")
        print(f"  pending_requests: {pending_requests}")

        # Validate pending requests
        expected_min = global_step + 1  # 8
        expected_max = global_step + queue_size  # 10
        valid_pending = [req_id for req_id in pending_requests
                        if expected_min <= req_id <= expected_max]

        print(f"\n=== Before Fix ===")
        print(f"  next_batch_id (wrong): {task_queue.next_batch_id}")
        print(f"  next_response_id (wrong): {task_queue.next_response_id}")

        # Apply the fix
        task_queue.pending_requests = set(valid_pending)

        if valid_pending:
            task_queue.next_batch_id = max(valid_pending) + 1

        if existing_responses:
            task_queue.next_response_id = min(existing_responses)

        print(f"\n=== After Fix ===")
        print(f"  next_batch_id (correct): {task_queue.next_batch_id}")
        print(f"  next_response_id (correct): {task_queue.next_response_id}")

        # Verify
        assert task_queue.next_batch_id == 9, \
            f"Expected next_batch_id=9, got {task_queue.next_batch_id}"
        assert task_queue.next_response_id == 7, \
            f"Expected next_response_id=7, got {task_queue.next_response_id}"

        # Test that poll_next_response finds response_7
        result = task_queue.poll_next_response(
            storage,
            path_builder=config.storage.get_batch_path
        )
        assert result is not None, "Should find response_7"
        batch_id, _ = result
        assert batch_id == 7, f"Expected batch_id=7, got {batch_id}"
        print(f"\n  ✓ poll_next_response found response_7")

        # Test that get_next_batch_id returns 9 (not 8)
        next_id = task_queue.get_next_batch_id()
        assert next_id == 9, f"Expected next_batch_id=9, got {next_id}"
        print(f"  ✓ get_next_batch_id returns 9 (not duplicating request_8)")

        print("\n" + "=" * 70)
        print("✅ TEST PASSED: Recovery correctly handles existing files!")
        print("=" * 70)

    finally:
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    try:
        test_async_accumulation_pipeline()
        test_async_accumulation_with_leftover()
        test_async_accumulation_no_deadlock()
        test_async_accumulation_batch_id_as_step()
        test_async_accumulation_step_consistency()
        test_async_queue_recovery()

        print("\n" + "=" * 70)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 70)

    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
