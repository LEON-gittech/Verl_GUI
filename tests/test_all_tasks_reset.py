#!/usr/bin/env python3
"""
Test script to validate all tasks from test_success_uitars1.5_wo_impossible.json
can reset successfully within 60s timeout.

Tests tasks in parallel batches and outputs a list of tasks that cannot reset.
"""

import sys
import time
import json
import os
import traceback
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add paths
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "OSWorld"))

from desktop_env.desktop_env import DesktopEnv

class TaskResetTester:
    def __init__(self, batch_size: int = 8):
        self.batch_size = batch_size
        self.failed_tasks = []
        self.successful_tasks = []
        self.skipped_tasks = []
        
    def load_task_ids(self, json_file_path: str) -> Dict[str, List[str]]:
        """Load task IDs from the JSON file."""
        print(f"Loading task IDs from {json_file_path}...")
        
        with open(json_file_path, 'r') as f:
            task_data = json.load(f)
        
        total_tasks = sum(len(tasks) for tasks in task_data.values())
        print(f"✓ Loaded {total_tasks} tasks across {len(task_data)} categories")
        
        for category, tasks in task_data.items():
            print(f"  {category}: {len(tasks)} tasks")
        
        return task_data
    
    def load_task_config(self, task_id: str, category: str) -> Optional[Dict]:
        """Load task configuration from evaluation_examples/examples directory."""
        # Use relative path from Verl-GUI root
        config_path = f"OSWorld/evaluation_examples/examples/{category}/{task_id}.json"
        
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"✗ Error loading config for {task_id}: {e}")
                return None
        else:
            print(f"✗ Config not found: {config_path}")
            return None
    
    def create_single_env(self, env_id: int) -> Optional[DesktopEnv]:
        """Create a single DesktopEnv instance."""
        try:
            env = DesktopEnv(
                action_space="pyautogui",
                headless=True,
                os_type="Ubuntu",
                provider_name="docker",
                require_a11y_tree=False,
                enable_recording=False,
                cache_dir=f"cache_dirs/cache_{env_id % 8}"
            )
            return env
        except Exception as e:
            print(f"✗ Failed to create env {env_id}: {e}")
            return None
    
    def test_single_task_reset(self, task_id: str, task_config: Dict, env_id: int) -> Tuple[str, bool, float, str]:
        """Test resetting a single task and return results."""
        from concurrent.futures import ThreadPoolExecutor, TimeoutError
        
        start_time = time.time()
        error_msg = ""
        env = None
        
        try:
            env = self.create_single_env(env_id)
            if env is None:
                return task_id, False, time.time() - start_time, "Failed to create environment"
            
            print(f"[{task_id[:8]}] Testing reset...")
            
            # Wrap env.reset() with timeout using ThreadPoolExecutor
            def reset_with_timeout():
                return env.reset(task_config=task_config)
            
            with ThreadPoolExecutor(max_workers=1) as timeout_executor:
                future = timeout_executor.submit(reset_with_timeout)
                try:
                    obs = future.result(timeout=60)  # 60s timeout for env.reset()
                except TimeoutError:
                    elapsed = time.time() - start_time
                    print(f"✗ [{task_id[:8]}] Reset timeout after 60s")
                    return task_id, False, elapsed, "Reset timeout after 60s"
            
            elapsed = time.time() - start_time
            
            if obs and "screenshot" in obs:
                print(f"✓ [{task_id[:8]}] Reset successful in {elapsed:.2f}s")
                return task_id, True, elapsed, ""
            else:
                error_msg = "Reset returned incomplete observation"
                print(f"✗ [{task_id[:8]}] {error_msg} in {elapsed:.2f}s")
                return task_id, False, elapsed, error_msg
                
        except Exception as e:
            elapsed = time.time() - start_time
            error_msg = str(e)[:200]
            print(f"✗ [{task_id[:8]}] Reset failed after {elapsed:.2f}s: {error_msg}")
            return task_id, False, elapsed, error_msg
        finally:
            if env:
                try:
                    env.close()
                except:
                    pass
    
    def test_task_batch(self, tasks_batch: List[Tuple[str, Dict]]) -> List[Tuple[str, bool, float, str]]:
        """Test a batch of tasks in parallel."""
        if not tasks_batch:
            return []
        
        print(f"\n{'='*60}")
        print(f"Testing batch of {len(tasks_batch)} tasks")
        print(f"{'='*60}")
        
        start_time = time.time()
        results = []
        
        with ThreadPoolExecutor(max_workers=min(self.batch_size, len(tasks_batch))) as executor:
            futures = {
                executor.submit(
                    self.test_single_task_reset, 
                    task_id, 
                    task_config, 
                    idx
                ): task_id
                for idx, (task_id, task_config) in enumerate(tasks_batch)
            }
            
            for future in as_completed(futures):
                try:
                    result = future.result()  # No timeout here - handled inside test_single_task_reset
                    results.append(result)
                except Exception as e:
                    task_id = futures[future]
                    print(f"✗ [{task_id[:8]}] Exception in batch test: {e}")
                    results.append((task_id, False, 60.0, f"Batch exception: {str(e)[:100]}"))
        
        batch_elapsed = time.time() - start_time
        successful = sum(1 for _, success, _, _ in results if success)
        failed = len(results) - successful
        
        print(f"\nBatch Results ({batch_elapsed:.1f}s total):")
        print(f"  ✓ Success: {successful}/{len(results)}")
        print(f"  ✗ Failed: {failed}/{len(results)}")
        
        return results
    
    def test_all_tasks(self, task_data: Dict[str, List[str]]):
        """Test all tasks from the loaded data."""
        print(f"\n{'='*60}")
        print("STARTING COMPREHENSIVE TASK RESET TEST")
        print(f"Batch size: {self.batch_size}")
        print(f"{'='*60}")
        
        overall_start = time.time()
        all_tasks_to_test = []
        
        # Prepare all tasks with their configurations
        for category, task_ids in task_data.items():
            print(f"\nPreparing {category} tasks...")
            category_loaded = 0
            
            for task_id in task_ids:
                task_config = self.load_task_config(task_id, category)
                if task_config:
                    all_tasks_to_test.append((task_id, task_config))
                    category_loaded += 1
                else:
                    self.skipped_tasks.append({
                        'task_id': task_id, 
                        'category': category, 
                        'reason': 'Config file not found'
                    })
            
            print(f"  ✓ Loaded {category_loaded}/{len(task_ids)} {category} tasks")
        
        total_to_test = len(all_tasks_to_test)
        print(f"\n✓ Total tasks to test: {total_to_test}")
        print(f"✗ Skipped tasks (no config): {len(self.skipped_tasks)}")
        
        if total_to_test == 0:
            print("No tasks to test!")
            return
        
        # Process tasks in batches
        batch_num = 0
        for i in range(0, total_to_test, self.batch_size):
            batch_num += 1
            batch = all_tasks_to_test[i:i + self.batch_size]
            
            print(f"\n{'='*60}")
            print(f"BATCH {batch_num}/{(total_to_test + self.batch_size - 1) // self.batch_size}")
            print(f"Testing tasks {i+1}-{min(i+len(batch), total_to_test)} of {total_to_test}")
            print(f"{'='*60}")
            
            batch_results = self.test_task_batch(batch)
            
            # Process batch results
            for task_id, success, elapsed, error in batch_results:
                if success:
                    self.successful_tasks.append({
                        'task_id': task_id,
                        'elapsed': elapsed
                    })
                else:
                    self.failed_tasks.append({
                        'task_id': task_id,
                        'elapsed': elapsed,
                        'error': error
                    })
            
            # Brief pause between batches
            if batch_num < (total_to_test + self.batch_size - 1) // self.batch_size:
                print(f"\nPausing 3 seconds before next batch...")
                time.sleep(3)
        
        overall_elapsed = time.time() - overall_start
        self.print_final_summary(overall_elapsed, total_to_test)
    
    def print_final_summary(self, total_time: float, total_tested: int):
        """Print comprehensive final summary."""
        print(f"\n{'='*60}")
        print("COMPREHENSIVE TEST SUMMARY")
        print(f"{'='*60}")
        
        successful_count = len(self.successful_tasks)
        failed_count = len(self.failed_tasks)
        skipped_count = len(self.skipped_tasks)
        
        print(f"\nOverall Results:")
        print(f"  ✓ Successful resets: {successful_count}")
        print(f"  ✗ Failed resets:     {failed_count}")
        print(f"  ⚠ Skipped (no config): {skipped_count}")
        print(f"  ⏱ Total time:        {total_time:.1f}s")
        
        if total_tested > 0:
            success_rate = (successful_count / total_tested) * 100
            print(f"  📈 Success rate:     {success_rate:.1f}%")
        
        # Failed tasks list
        if self.failed_tasks:
            print(f"\n{'='*60}")
            print(f"FAILED TASKS LIST ({len(self.failed_tasks)} tasks)")
            print(f"{'='*60}")
            
            for task in self.failed_tasks:
                print(f"  - {task['task_id']} (after {task['elapsed']:.1f}s): {task['error'][:80]}")
        
        # Export results
        self.export_failed_tasks()
    
    def export_failed_tasks(self):
        """Export failed tasks to a JSON file."""
        if not self.failed_tasks:
            print("✓ No failed tasks to export!")
            return
        
        export_data = {
            "failed_tasks": [task['task_id'] for task in self.failed_tasks],
            "failed_with_details": self.failed_tasks,
            "summary": {
                "total_failed": len(self.failed_tasks),
                "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
        }
        
        output_file = f"failed_tasks_{int(time.time())}.json"
        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"📁 Failed tasks exported to: {output_file}")

def main():
    """Main function."""
    JSON_FILE = "OSWorld/test_success_uitars1.5_wo_impossible.json"
    BATCH_SIZE = 8
    
    print("="*60)
    print("COMPREHENSIVE TASK RESET VALIDATION")
    print("="*60)
    
    try:
        tester = TaskResetTester(batch_size=BATCH_SIZE)
        task_data = tester.load_task_ids(JSON_FILE)
        tester.test_all_tasks(task_data)
        
        return 1 if tester.failed_tasks else 0
            
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        return 130
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())
