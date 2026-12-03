#!/usr/bin/env python3
"""
Test script for multiple DesktopEnv instances resetting in parallel.
Tests with real OSWorld task configurations (LibreOffice, GIMP).
"""

import os
import sys
import time
import traceback
import threading
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add paths
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "OSWorld"))

from desktop_env.desktop_env import DesktopEnv

# Real OSWorld task configurations from evaluation examples
TEST_TASKS = [
    {
        "id": "357ef137-7eeb-4c80-a3bb-0951f26a8aff",
        "snapshot": "libreoffice_calc",
        "instruction": "I have calculated the total work hours from the everday hours. And I have an hourly rate. Now I want to multiply the total hours with the hourly rate to get a total earned amount. However, I can't get a correct answer by directly multiply the two cells. Here the \"total hours\" is of time and \"hourly rate\" is just a number. How can I get the correct product of them?",
        "source": "https://www.reddit.com/r/excel/comments/17zny8u/calculating_total_amount_earned_from_total_hours/",
        "config": [
            {
                "type": "download",
                "parameters": {
                    "files": [
                        {
                            "url": "http://127.0.0.1:5000/get/357ef137-7eeb-4c80-a3bb-0951f26a8aff.json/Multiply_Time_Number.xlsx",
                            "path": "/home/user/Multiply_Time_Number.xlsx"
                        }
                    ]
                }
            },
            {
                "type": "open",
                "parameters": {
                    "path": "/home/user/Multiply_Time_Number.xlsx"
                }
            }
        ],
        "trajectory": "trajectories/357ef137-7eeb-4c80-a3bb-0951f26a8aff",
        "related_apps": ["libreoffice calc"],
        "evaluator": {
            "postconfig": [
                {
                    "type": "activate_window",
                    "parameters": {
                        "window_name": "Multiply_Time_Number.xlsx - LibreOffice Calc",
                        "strict": True
                    }
                },
                {
                    "type": "sleep",
                    "parameters": {"seconds": 0.5}
                },
                {
                    "type": "execute",
                    "parameters": {
                        "command": ["python", "-c", "import pyautogui; pyautogui.hotkey(\"ctrl\", \"s\");"]
                    }
                },
                {
                    "type": "sleep",
                    "parameters": {"seconds": 0.5}
                }
            ],
            "func": "compare_table",
            "result": {
                "type": "vm_file",
                "path": "/home/user/Multiply_Time_Number.xlsx",
                "dest": "Multiply_Time_Number.xlsx"
            },
            "options": {
                "rules": [
                    {
                        "type": "check_cell",
                        "sheet_idx": 0,
                        "coordinate": "E3",
                        "props": {
                            "value": {
                                "method": "approx:0.001",
                                "ref": 191.6667
                            }
                        }
                    }
                ]
            }
        }
    },
    {
        "id": "b148e375-fe0b-4bec-90e7-38632b0d73c2",
        "snapshot": "gimp",
        "instruction": "Could you assist me in adding a new layer and naming it 'Square'?",
        "source": "https://www.quora.com/How-do-I-add-layers-in-GIMP",
        "config": [
            {
                "type": "download",
                "parameters": {
                    "files": [
                        {
                            "url": "http://127.0.0.1:5000/get/b148e375-fe0b-4bec-90e7-38632b0d73c2.json/white_background.xcf",
                            "path": "/home/user/Desktop/white_background.xcf"
                        }
                    ]
                }
            },
            {
                "type": "launch",
                "parameters": {
                    "command": ["gimp", "/home/user/Desktop/white_background.xcf"]
                }
            }
        ],
        "trajectory": "trajectories/",
        "related_apps": ["gimp"],
        "evaluator": {
            "postconfig": [
                {
                    "type": "execute",
                    "parameters": {
                        "command": ["python3", "-c", "import pyautogui; pyautogui.hotkey([\"ctrl\", \"q\"]);"]
                    }
                },
                {
                    "type": "sleep",
                    "parameters": {"seconds": 0.5}
                }
            ],
            "func": "check_config_status",
            "expected": {
                "type": "rule",
                "rules": {
                    "type:": "key-value",
                    "key": "layer-new-name",
                    "value": "\"Square\""
                }
            },
            "result": {
                "type": "gimp_config_file",
                "file_name": "gimprc",
                "dest": "gimprc"
            }
        }
    },
    {
        "id": "77b8ab4d-994f-43ac-8930-8ca087d7c4b4",
        "snapshot": "gimp",
        "instruction": "Could you assist me in placing my photo on the desktop and renaming it to export.jpg?",
        "source": "https://superuser.com/questions/1636113/how-to-get-gimp-to-recognize-images-or-pictures-folder-as-the-default-folder-for",
        "config": [
            {
                "type": "download",
                "parameters": {
                    "files": [
                        {
                            "url": "http://127.0.0.1:5000/get/77b8ab4d-994f-43ac-8930-8ca087d7c4b4.json/The_Lost_River_Of_Dreams.jpg",
                            "path": "/home/user/Desktop/The_Lost_River_Of_Dreams.jpg"
                        }
                    ]
                }
            },
            {
                "type": "launch",
                "parameters": {
                    "command": ["gimp", "/home/user/Desktop/The_Lost_River_Of_Dreams.jpg"]
                }
            }
        ],
        "trajectory": "trajectories/",
        "related_apps": ["gimp"],
        "evaluator": {
            "func": "check_file_exists_and_structure_sim",
            "expected": {
                "type": "vm_file",
                "path": "/home/user/Desktop/The_Lost_River_Of_Dreams.jpg",
                "dest": "The_Lost_River_Of_Dreams.jpg"
            },
            "result": {
                "type": "vm_file",
                "path": "/home/user/Desktop/export.jpg",
                "dest": "export.jpg"
            }
        }
    }
]

def create_single_env(env_id: int) -> DesktopEnv:
    """Create a single DesktopEnv instance."""
    print(f"Creating DesktopEnv {env_id}...")
    
    env = DesktopEnv(
        action_space="pyautogui",
        headless=True,
        os_type="Ubuntu",
        provider_name="docker",
        require_a11y_tree=False,
        enable_recording=False,
        cache_dir="cache_dirs/cache_0"  # Shared cache like in EnvWorker
    )
    
    print(f"✓ Created DesktopEnv {env_id}")
    return env

def reset_single_env(env_id: int, env: DesktopEnv, task_config: Dict) -> Tuple[int, bool, float]:
    """Reset a single environment and return results."""
    start_time = time.time()
    
    try:
        print(f"[Env {env_id}] Starting reset...")
        obs = env.reset(task_config=task_config)
        elapsed = time.time() - start_time
        
        # Check if reset was successful
        if obs and "screenshot" in obs:
            print(f"✓ [Env {env_id}] Reset successful in {elapsed:.2f}s")
            return env_id, True, elapsed
        else:
            print(f"✗ [Env {env_id}] Reset returned incomplete observation in {elapsed:.2f}s")
            return env_id, False, elapsed
            
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"✗ [Env {env_id}] Reset failed after {elapsed:.2f}s: {e}")
        return env_id, False, elapsed

def test_sequential_reset(num_envs: int = 4):
    """Test resetting environments sequentially."""
    print("\n" + "="*60)
    print(f"Testing Sequential Reset of {num_envs} Environments")
    print("="*60)
    
    envs = []
    results = []
    
    # Create environments
    for i in range(num_envs):
        try:
            env = create_single_env(i)
            envs.append(env)
        except Exception as e:
            print(f"✗ Failed to create env {i}: {e}")
            return
    
    # Reset sequentially
    start_time = time.time()
    for i, env in enumerate(envs):
        env_id, success, elapsed = reset_single_env(i, env, TEST_TASK)
        results.append((env_id, success, elapsed))
    
    total_elapsed = time.time() - start_time
    
    # Analyze results
    success_count = sum(1 for _, success, _ in results if success)
    failed_count = len(results) - success_count
    
    print("\n" + "-"*40)
    print(f"Sequential Results (Total: {total_elapsed:.2f}s):")
    print(f"  Success: {success_count}/{num_envs} ({success_count/num_envs*100:.1f}%)")
    print(f"  Failed:  {failed_count}/{num_envs} ({failed_count/num_envs*100:.1f}%)")
    print("-"*40)
    
    # Cleanup
    for env in envs:
        try:
            env.close()
        except:
            pass
    
    return success_count, failed_count

def test_parallel_reset(num_envs: int = 8, task_config: Dict = None):
    """Test resetting environments in parallel using ThreadPoolExecutor."""
    if task_config is None:
        task_config = TEST_TASKS[0]  # Default to LibreOffice task
        
    task_name = task_config.get('snapshot', 'unknown')
    task_id = task_config['id'][:8]
    
    print("\n" + "="*60)
    print(f"Testing Parallel Reset of {num_envs} Environments")
    print(f"Task: {task_name} (ID: {task_id})")
    print("="*60)
    
    envs = []
    
    # Create environments
    for i in range(num_envs):
        try:
            env = create_single_env(i)
            envs.append((i, env))
        except Exception as e:
            print(f"✗ Failed to create env {i}: {e}")
            return 0, num_envs
    
    # Reset in parallel with same task (simulating rollout behavior)
    start_time = time.time()
    results = []
    
    with ThreadPoolExecutor(max_workers=num_envs) as executor:
        # Submit all reset tasks with the SAME task config
        futures = {
            executor.submit(reset_single_env, env_id, env, task_config): env_id
            for env_id, env in envs
        }
        
        # Collect results as they complete
        for future in as_completed(futures):
            try:
                result = future.result(timeout=60)
                results.append(result)
            except Exception as e:
                env_id = futures[future]
                print(f"✗ [Env {env_id}] Exception in parallel reset: {e}")
                results.append((env_id, False, 0))
    
    total_elapsed = time.time() - start_time
    
    # Analyze results
    success_count = sum(1 for _, success, _ in results if success)
    failed_count = len(results) - success_count
    
    print("\n" + "-"*40)
    print(f"Parallel Results for {task_name} (Total: {total_elapsed:.2f}s):")
    print(f"  Success: {success_count}/{num_envs} ({success_count/num_envs*100:.1f}%)")
    print(f"  Failed:  {failed_count}/{num_envs} ({failed_count/num_envs*100:.1f}%)")
    
    if total_elapsed > 60:
        print(f"  ⚠️  WARNING: Reset took {total_elapsed:.2f}s (> 1 minute)")
    
    print("-"*40)
    
    # Cleanup
    for _, env in envs:
        try:
            env.close()
        except:
            pass
    
    return success_count, failed_count

def test_retry_mechanism(num_envs: int = 2, max_retries: int = 8):
    """Test the retry mechanism similar to EnvWorker.reset()."""
    print("\n" + "="*60)
    print(f"Testing Retry Mechanism ({max_retries} retries per env)")
    print("="*60)
    
    for env_id in range(num_envs):
        print(f"\n[Env {env_id}] Testing retry mechanism...")
        
        env = None
        trial_time = 0
        success = False
        
        while trial_time < max_retries:
            try:
                if env is None:
                    env = create_single_env(env_id)
                
                print(f"[Env {env_id}] Reset attempt {trial_time + 1}/{max_retries}")
                
                obs = env.reset(task_config=TEST_TASK)
                
                if obs and "screenshot" in obs:
                    print(f"✓ [Env {env_id}] Reset successful on attempt {trial_time + 1}")
                    success = True
                    break
                    
            except Exception as e:
                trial_time += 1
                print(f"[Env {env_id}] Reset exception on attempt {trial_time}: {e}")
                if trial_time == 1:
                    print(f"[Env {env_id}] Error details: {traceback.format_exc()}")
        
        if not success:
            print(f"✗ [Env {env_id}] Failed after {max_retries} retries")
        
        # Cleanup
        if env:
            try:
                env.close()
            except:
                pass

def main():
    """Main test function - tests 8 parallel environments with real OSWorld tasks."""
    print("="*60)
    print("Multi-Environment Parallel Reset Test")
    print("Testing 8 environments with real OSWorld tasks")
    print("="*60)
    
    try:
        overall_start = time.time()
        results_by_task = []
        
        # Test all three task types with 8 parallel environments
        for task_idx, task_config in enumerate(TEST_TASKS):
            task_name = task_config.get('snapshot', 'unknown')
            task_id = task_config['id'][:8]
            
            print(f"\n{'='*60}")
            print(f"Task {task_idx + 1}/3: {task_name}")
            print(f"ID: {task_id}")
            print(f"{'='*60}")
            
            # Test with 8 environments in parallel (simulating production load)
            success, failed = test_parallel_reset(num_envs=8, task_config=task_config)
            
            results_by_task.append({
                'task_name': task_name,
                'task_id': task_id,
                'success': success,
                'failed': failed,
                'total': success + failed
            })
            
            # Short pause between task types to avoid resource contention
            if task_idx < len(TEST_TASKS) - 1:
                print(f"\nPausing 5 seconds before next task type...")
                time.sleep(5)
        
        overall_time = time.time() - overall_start
        
        # Final Summary
        print("\n" + "="*60)
        print("FINAL SUMMARY")
        print("="*60)
        
        total_tests = sum(r['total'] for r in results_by_task)
        total_success = sum(r['success'] for r in results_by_task)
        total_failed = sum(r['failed'] for r in results_by_task)
        
        print("\nPer-Task Results (8 environments each):")
        for result in results_by_task:
            success_rate = (result['success'] / result['total'] * 100) if result['total'] > 0 else 0
            status = "✅" if success_rate == 100 else "⚠️" if success_rate >= 50 else "❌"
            print(f"  {status} {result['task_name']}: {result['success']}/{result['total']} ({success_rate:.1f}%)")
        
        print(f"\nOverall Results:")
        print(f"  Total Tests: {total_tests}")
        print(f"  Success: {total_success} ({total_success/total_tests*100:.1f}%)")
        print(f"  Failed: {total_failed} ({total_failed/total_tests*100:.1f}%)")
        print(f"  Total Time: {overall_time:.1f}s")
        
        if overall_time > 180:
            print(f"\n⚠️  PERFORMANCE WARNING:")
            print(f"  Total time {overall_time:.1f}s exceeds 3 minutes")
            print(f"  This indicates Docker container startup contention")
        
        # Diagnosis
        if total_success < total_tests * 0.8:  # Less than 80% success
            print("\n⚠️  ISSUES DETECTED:")
            print("Possible causes:")
            print("  - Docker container resource limits")
            print("  - File download failures")
            print("  - Application launch timeouts")
            print("  - QEMU VM initialization delays")
        else:
            print("\n✅ Environment reset working well!")
        
        print("="*60)
        
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()