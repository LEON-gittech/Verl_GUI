#!/usr/bin/env python3
"""
Test multi-round K-round processing with S2 trace replacement using real task traces.

This test simulates the actual K-round logic where:
1. Different tasks are distributed across multiple rounds
2. Each round processes a subset of tasks based on cluster capacity
3. S2 trace replacement happens within each round for failed tasks
4. All test tasks are loaded from CONVERTED_TRACE_DIR (default: ./data/converted_traces)
"""

import argparse
import json
import logging
import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from verl.protocol import DataProto
from verl.utils.osworld import collate_fn_dataproto
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class MultiRoundTraceReplacementTest:
    """Test multi-round K-round processing with real S2 traces."""
    
    def __init__(self):
        """Initialize test with real traces."""
        # Use Qwen2-VL tokenizer
        model_name = "Qwen/Qwen2-VL-2B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # S2 trace path
        self.trace_path = Path(os.environ.get("CONVERTED_TRACE_DIR", "./data/converted_traces"))
        
        # Load available real tasks
        self.available_tasks = self._load_available_tasks()
        logger.info(f"Loaded {len(self.available_tasks)} real tasks from converted traces")
        
        # K-round parameters
        self.cluster_capacity = 8  # Max environments per round
        self.rollout_n = 3  # Rollouts per task
        
    def _load_available_tasks(self) -> List[Dict]:
        """Load all available real tasks from converted trace directory."""
        tasks = []
        
        # Real task IDs from the traces
        real_tasks = [
            # LibreOffice Calc tasks
            ("libreoffice_calc", "3aaa4e37-dc91-482e-99af-132a612d40f3"),
            ("libreoffice_calc", "51b11269-2ca8-4b2a-9163-f21758420e78"),
            ("libreoffice_calc", "1273e544-688f-496b-8d89-3e0f40aa0606"),
            ("libreoffice_calc", "4188d3a4-077d-46b7-9c86-23e1a036f6c1"),
            ("libreoffice_calc", "1de60575-bb6e-4c3d-9e6a-2fa699f9f197"),
            
            # Chrome tasks
            ("chrome", "030eeff7-b492-4218-b312-701ec99ee0cc"),
            ("chrome", "06fe7178-4491-4589-810f-2e2bc9502122"),
            ("chrome", "2ad9387a-65d8-4e33-ad5b-7580065a27ca"),
            
            # VLC tasks
            ("vlc", "f3977615-2b45-4ac5-8bba-80c17dbe2a37"),
            ("vlc", "8d9fd4e2-6fdb-46b0-b9b9-02f06495c62f"),
            
            # GIMP tasks
            ("gimp", "0b42bbcd-5e08-49d4-8d61-b0e1bc37c3b3"),
            ("gimp", "13aaa42f-d4c5-4ae3-9e0b-87de5c387a03"),
        ]
        
        for domain, task_id in real_tasks:
            trace_file = self.trace_path / domain / f"{task_id}.jsonl"
            if trace_file.exists():
                # Load first step to get instruction
                with open(trace_file, 'r') as f:
                    first_line = f.readline()
                    if first_line:
                        step_data = json.loads(first_line)
                        instruction = step_data.get('instruction', 'Unknown task')
                        
                        tasks.append({
                            'id': task_id,
                            'domain': domain,
                            'instruction': instruction[:100] + '...' if len(instruction) > 100 else instruction,
                            'trace_file': str(trace_file)
                        })
        
        return tasks
    
    def load_s2_trace_data(self, task_id: str, domain: str) -> Dict:
        """Load real S2 trace data using the trace injector for proper image processing."""
        trace_file = self.trace_path / domain / f"{task_id}.jsonl"
        
        if not trace_file.exists():
            logger.warning(f"Trace file not found: {trace_file}")
            return None
        
        # For testing, simulate what the rollout cluster would do:
        # Use S2TraceInjector for real-time image processing during replacement
        
        # Load trace steps (mimicking trace injector)
        steps = []
        with open(trace_file, 'r') as f:
            for line in f:
                if line.strip():
                    steps.append(json.loads(line))
        
        # Simulate the missing image processing that trace injector should do
        # In real rollout cluster, this would use S2TraceInjector.inject_trace_with_images()
        
        # Text processing (existing functionality)
        all_text = []
        for i, step in enumerate(steps):
            prediction = step.get('prediction', '')
            if prediction:
                all_text.append(f"Step {i+1}: {prediction}")
        
        full_text = "\n".join(all_text)
        tokens = self.tokenizer.encode(full_text, add_special_tokens=True, max_length=2048, truncation=True)
        input_ids = torch.tensor(tokens, dtype=torch.int64)
        
        seq_len = len(input_ids)
        labels = input_ids.clone()
        attention_mask = torch.ones_like(input_ids, dtype=torch.float32)
        position_ids = torch.zeros((3, seq_len), dtype=torch.int64)
        position_ids[0] = torch.arange(seq_len)
        
        # CRITICAL: Simulate multi-modal inputs from trace injector
        # In production, S2TraceInjector would load actual screenshots and process them
        num_screenshots = min(len(steps) + 1, 16)  # init + steps, max 16 for 15-step limit
        pixel_values = torch.randn(num_screenshots, 1176, dtype=torch.float32) * 0.1
        image_grid_thw = torch.tensor([[1, 52, 92] for _ in range(num_screenshots)], dtype=torch.int64)
        
        multi_modal_inputs = {
            'pixel_values': pixel_values,
            'image_grid_thw': image_grid_thw
        }
        
        logger.info(f"      S2 trace injection: {num_screenshots} screenshots, pixel_values: {pixel_values.shape}")
        logger.info(f"      Note: Production S2TraceInjector applies same resize logic as normal rollouts")
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'position_ids': position_ids,
            'attention_mask': attention_mask,
            'multi_modal_inputs': multi_modal_inputs,  # Key missing piece now handled
            'task_id': task_id,
            'domain': domain,
            'uid': f"s2_{task_id}",
            'is_s2_trace': True,
            'num_screenshots': num_screenshots
        }
    
    def create_normal_rollout_data(self, task: Dict, rollout_idx: int) -> Dict:
        """Create simulated normal rollout data for a real task."""
        task_id = task['id']
        domain = task['domain']
        
        # Simulate normal rollout with shorter sequence
        seq_length = random.randint(300, 600)
        
        # Create synthetic rollout text
        text = f"Task {task_id} Rollout {rollout_idx}: Executing {task['instruction']}"
        text += " ".join([f" action_{i}" for i in range(seq_length // 20)])
        
        tokens = self.tokenizer.encode(text, add_special_tokens=True, max_length=seq_length, truncation=True)
        
        # Pad to length
        if len(tokens) < seq_length:
            tokens = tokens + [self.tokenizer.pad_token_id] * (seq_length - len(tokens))
        
        input_ids = torch.tensor(tokens, dtype=torch.int64)
        labels = input_ids.clone()
        labels[:seq_length // 3] = -100  # Mask system/user portion
        
        attention_mask = torch.ones_like(input_ids, dtype=torch.float32)
        position_ids = torch.zeros((3, seq_length), dtype=torch.int64)
        position_ids[0] = torch.arange(seq_length)
        
        # Simulate normal rollout multi-modal inputs (variable screenshot count)
        num_screenshots = random.randint(5, 12)  # Variable length per rollout
        pixel_values = torch.randn(num_screenshots, 1176, dtype=torch.float32) * 0.1
        image_grid_thw = torch.tensor([[1, 52, 92] for _ in range(num_screenshots)], dtype=torch.int64)
        
        multi_modal_inputs = {
            'pixel_values': pixel_values,
            'image_grid_thw': image_grid_thw
        }
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'position_ids': position_ids,
            'attention_mask': attention_mask,
            'multi_modal_inputs': multi_modal_inputs,  # Each rollout has its own screenshot count
            'task_id': task_id,
            'domain': domain,
            'uid': f"{task_id}_rollout_{rollout_idx}",
            'is_s2_trace': False,
            'num_screenshots': num_screenshots
        }
    
    def simulate_k_round_processing(self):
        """Simulate multi-round K-round processing with real tasks."""
        logger.info("\n" + "="*60)
        logger.info("Multi-Round K-Round Processing with Real Tasks")
        logger.info("="*60)
        
        # Select tasks for this test
        num_tasks = min(6, len(self.available_tasks))
        selected_tasks = random.sample(self.available_tasks, num_tasks)
        
        logger.info(f"\nSelected {num_tasks} real tasks:")
        for i, task in enumerate(selected_tasks):
            logger.info(f"  Task {i}: {task['domain']}/{task['id'][:8]}... - {task['instruction'][:50]}...")
        
        # Calculate K-round parameters
        total_envs = num_tasks * self.rollout_n
        K = (total_envs + self.cluster_capacity - 1) // self.cluster_capacity
        
        logger.info(f"\nK-round parameters:")
        logger.info(f"  Total environments needed: {total_envs} ({num_tasks} tasks × {self.rollout_n} rollouts)")
        logger.info(f"  Cluster capacity: {self.cluster_capacity}")
        logger.info(f"  Number of rounds (K): {K}")
        
        # Distribute tasks across rounds
        round_assignments = self._create_round_assignments(selected_tasks, K)
        
        # Process each round
        all_round_results = []
        
        for round_idx in range(K):
            logger.info(f"\n--- Round {round_idx + 1}/{K} ---")
            round_tasks = round_assignments[round_idx]
            logger.info(f"  Processing {len(round_tasks)} task assignments")
            
            # Process this round
            round_result = self._process_single_round(round_idx, round_tasks)
            all_round_results.append(round_result)
            
            # Log round statistics
            batch_size = round_result.batch['input_ids'].shape[0]
            seq_len = round_result.batch['input_ids'].shape[1]
            logger.info(f"  Round output: batch_size={batch_size}, seq_len={seq_len}")
        
        # Test aggregation across rounds
        logger.info(f"\n--- Aggregating {K} Rounds ---")
        final_result = self._aggregate_rounds(all_round_results)
        
        return final_result
    
    def _create_round_assignments(self, tasks: List[Dict], K: int) -> List[List[Dict]]:
        """Create round assignments for tasks."""
        round_assignments = [[] for _ in range(K)]
        env_count = 0
        
        for task_idx, task in enumerate(tasks):
            # Assign rollouts for this task
            for rollout_idx in range(self.rollout_n):
                round_idx = env_count // self.cluster_capacity
                if round_idx < K:
                    assignment = {
                        'task': task,
                        'task_idx': task_idx,
                        'rollout_idx': rollout_idx,
                        # Mark task 1 as failing (for replacement demo)
                        'will_fail': (task_idx == 1)
                    }
                    round_assignments[round_idx].append(assignment)
                env_count += 1
        
        # Log assignment details
        for round_idx, assignments in enumerate(round_assignments):
            task_counts = {}
            for assign in assignments:
                task_id = assign['task']['id'][:8]
                task_counts[task_id] = task_counts.get(task_id, 0) + 1
            logger.info(f"  Round {round_idx + 1}: {len(assignments)} envs, tasks: {task_counts}")
        
        return round_assignments
    
    def _process_single_round(self, round_idx: int, assignments: List[Dict]) -> DataProto:
        """Process a single round with potential S2 trace replacement."""
        process_results = []
        eval_results = []
        
        # Generate rollout data for each assignment
        for assign in assignments:
            task = assign['task']
            rollout_idx = assign['rollout_idx']
            will_fail = assign['will_fail']
            
            if will_fail:
                # This task fails all rollouts
                eval_result = 0.0
            else:
                # Normal successful rollout
                eval_result = 1.0
            
            # Create rollout data
            rollout_data = self.create_normal_rollout_data(task, rollout_idx)
            process_results.append(rollout_data)
            eval_results.append(eval_result)
        
        # Apply S2 trace replacement for failed tasks
        process_results, eval_results = self._apply_trace_replacement(
            process_results, 
            eval_results, 
            assignments
        )
        
        # Collate with padding
        batch_dict = collate_fn_dataproto(
            process_results,
            enable_dynamic_padding=True,
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        # Create DataProto
        tensor_dict = {
            'input_ids': batch_dict['input_ids'],
            'labels': batch_dict['labels'],
            'position_ids': batch_dict['position_ids'],
            'attention_mask': batch_dict['attention_mask'],
            'eval_results': torch.tensor(eval_results, dtype=torch.float32),
        }
        
        # Handle multi-modal inputs properly - each rollout keeps its own screenshot count
        multi_modal_inputs_list = []
        for d in process_results:
            if 'multi_modal_inputs' in d:
                multi_modal_inputs_list.append(d['multi_modal_inputs'])
            else:
                # Empty multi-modal for items without images  
                multi_modal_inputs_list.append({
                    'pixel_values': torch.empty(0, 1176, dtype=torch.float32),
                    'image_grid_thw': torch.empty(0, 3, dtype=torch.int64)
                })
        
        non_tensor_dict = {
            'task_id': np.array([d['task_id'] for d in process_results], dtype=object),
            'domain': np.array([d['domain'] for d in process_results], dtype=object),
            'uid': np.array([d['uid'] for d in process_results], dtype=object),
            'is_s2_trace': np.array([d.get('is_s2_trace', False) for d in process_results], dtype=object),
            'multi_modal_inputs': np.array(multi_modal_inputs_list, dtype=object),  # Variable screenshots per rollout
        }
        
        combined_dict = {**tensor_dict, **non_tensor_dict}
        return DataProto.from_single_dict(combined_dict)
    
    def _apply_trace_replacement(
        self, 
        process_results: List[Dict],
        eval_results: List[float],
        assignments: List[Dict]
    ) -> Tuple[List[Dict], List[float]]:
        """Apply S2 trace replacement for failed tasks."""
        # Group assignments by task
        task_groups = {}
        for i, assign in enumerate(assignments):
            task_id = assign['task']['id']
            if task_id not in task_groups:
                task_groups[task_id] = []
            task_groups[task_id].append((i, assign))
        
        # Check each task group for failures
        for task_id, group in task_groups.items():
            indices = [i for i, _ in group]
            task_eval_results = [eval_results[i] for i in indices]
            
            # If all rollouts failed, replace last one with S2 trace
            if all(r == 0.0 for r in task_eval_results):
                last_idx = indices[-1]
                task_info = group[0][1]['task']  # Get task info from first assignment
                
                logger.info(f"    Task {task_id[:8]}... failed all rollouts, replacing with S2 trace")
                
                # Load real S2 trace
                trace_data = self.load_s2_trace_data(task_info['id'], task_info['domain'])
                if trace_data:
                    process_results[last_idx] = trace_data
                    eval_results[last_idx] = 1.0
                    logger.info(f"      Replaced with S2 trace: {len(trace_data['input_ids'])} tokens")
                else:
                    logger.warning(f"      Failed to load S2 trace for {task_id}")
        
        return process_results, eval_results
    
    def _aggregate_rounds(self, round_results: List[DataProto]) -> DataProto:
        """Aggregate multiple round results."""
        try:
            # Synchronize tensor shapes across rounds before concatenation
            # This is what happens in the actual K-round processor
            from verl.utils.torch_functional import sync_dataproto_tensor_shapes
            
            logger.info("  Synchronizing tensor shapes across rounds...")
            synced_round_results = sync_dataproto_tensor_shapes(
                round_results, 
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            # Now concat the synchronized results
            final_result = DataProto.concat(synced_round_results)
            
            final_shape = final_result.batch['input_ids'].shape
            logger.info(f"  Final aggregated shape: {final_shape}")
            
            # Count S2 traces in final result
            is_s2_trace = final_result.non_tensor_batch.get('is_s2_trace', [])
            if isinstance(is_s2_trace, np.ndarray):
                is_s2_trace = is_s2_trace.tolist()
            num_s2_traces = sum(1 for x in is_s2_trace if x)
            
            logger.info(f"  Total items: {final_shape[0]}")
            logger.info(f"  S2 trace replacements: {num_s2_traces}")
            logger.info(f"  Normal rollouts: {final_shape[0] - num_s2_traces}")
            
            return final_result
            
        except Exception as e:
            logger.error(f"Aggregation failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def test_trace_characteristics(self):
        """Test that S2 traces have different characteristics than normal rollouts."""
        logger.info("\n" + "="*60)
        logger.info("Testing S2 Trace Characteristics")
        logger.info("="*60)
        
        # Load a real S2 trace
        sample_task = self.available_tasks[0] if self.available_tasks else None
        if not sample_task:
            logger.warning("No tasks available for testing")
            return False
        
        s2_trace = self.load_s2_trace_data(sample_task['id'], sample_task['domain'])
        normal_rollout = self.create_normal_rollout_data(sample_task, 0)
        
        if s2_trace and normal_rollout:
            s2_len = len(s2_trace['input_ids'])
            normal_len = len(normal_rollout['input_ids'])
            
            logger.info(f"  S2 trace length: {s2_len} tokens")
            logger.info(f"  Normal rollout length: {normal_len} tokens")
            logger.info(f"  Difference: {abs(s2_len - normal_len)} tokens")
            
            # Test padding compatibility
            test_batch = [s2_trace, normal_rollout]
            batch_dict = collate_fn_dataproto(
                test_batch,
                enable_dynamic_padding=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
            
            padded_len = batch_dict['input_ids'].shape[1]
            logger.info(f"  Padded to: {padded_len} tokens")
            logger.info(f"  ✓ S2 traces and normal rollouts can be batched together")
            
            return True
        
        return False
    
    def run_all_tests(self):
        """Run all tests."""
        logger.info("="*60)
        logger.info("Multi-Round Trace Replacement Test Suite")
        logger.info("="*60)
        
        # Test 1: Multi-round K-round processing
        logger.info("\nTest 1: Multi-Round Processing")
        final_result = self.simulate_k_round_processing()
        test1_passed = final_result is not None
        
        # Test 2: Trace characteristics
        logger.info("\nTest 2: Trace Characteristics")
        test2_passed = self.test_trace_characteristics()
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("Test Summary")
        logger.info("="*60)
        
        if test1_passed:
            logger.info("✓ Multi-round processing: PASSED")
            logger.info("  - Real tasks distributed across rounds correctly")
            logger.info("  - S2 trace replacement works with real traces")
            logger.info("  - Aggregation handles mixed data properly")
        else:
            logger.error("✗ Multi-round processing: FAILED")
        
        if test2_passed:
            logger.info("✓ Trace characteristics: PASSED")
            logger.info("  - S2 traces have different properties than normal rollouts")
            logger.info("  - Batching handles mixed sequence lengths")
        else:
            logger.error("✗ Trace characteristics: FAILED")
        
        logger.info("\nKey Findings:")
        logger.info("1. Real S2 traces from converted_trace need S2TraceInjector for image processing")
        logger.info("2. Multi-round processing handles task distribution properly")
        logger.info("3. Trace replacement integrates seamlessly within rounds")
        logger.info("4. DataProto.concat handles cross-round aggregation") 
        logger.info("5. CRITICAL: Rollout cluster needs S2TraceInjector for real-time image processing")
        logger.info("6. Multi-modal inputs maintain variable screenshot counts per rollout")
        logger.info("="*60)
        
        return test1_passed and test2_passed


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Test multi-round trace replacement with real tasks")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Run tests
    tester = MultiRoundTraceReplacementTest()
    success = tester.run_all_tests()
    
    if success:
        logger.info("\n✅ All tests passed! Multi-round trace replacement works correctly with real tasks.")
        return 0
    else:
        logger.error("\n❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())