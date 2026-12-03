#!/usr/bin/env python3
"""
Test script for 4 SimplifiedEnvWorkers on a single node (local node).
This isolates the issue from cross-node resource contention.
Tests with 3 different task IDs sequentially.
"""

import ray
import sys
import time
import traceback
import socket
from pathlib import Path
from typing import Dict, List

# Add paths
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "OSWorld"))

# Import SimplifiedEnvWorker and test tasks from the main test file
# Note: TEST_TASKS now uses Google Drive URLs instead of local file server
# to avoid network saturation when testing at scale
from test_ray_cluster_kvm import SimplifiedEnvWorker, TEST_TASKS

def test_single_node_4_envs():
    """Test 4 environments on local node with 3 tasks."""
    
    # Get local IP address (not localhost)
    def get_local_ip():
        # Try to get the actual network IP (not 127.0.0.1)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Connect to a public DNS server to find our local IP
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
        finally:
            s.close()
        return local_ip
    
    local_ip = get_local_ip()
    
    print("="*60)
    print(f"Single Node Test: 4 Environments on Local Node ({local_ip})")
    print("="*60)
    
    # Try to connect to existing Ray cluster, or start a new one
    local_node_resource = f"docker:{local_ip}"
    
    try:
        # First try to connect to existing cluster
        ray.init(address="auto", ignore_reinit_error=True)
        print("✓ Connected to existing Ray cluster")
    except:
        # If no cluster exists, start Ray locally with docker resources
        print(f"No existing Ray cluster found. Starting local Ray with docker resources...")
        ray.init(
            ignore_reinit_error=True,
            resources={local_node_resource: 8}
        )
        print(f"✓ Started local Ray with resource {local_node_resource}: 8")
    
    # Get cluster resources
    resources = ray.cluster_resources()
    
    # Verify the local node resource exists
    if local_node_resource not in resources:
        print(f"✗ Could not find local node resource ({local_node_resource})")
        print("Available resources:", [r for r in resources.keys() if "docker:" in r])
        # Try to add the resource if not found
        print(f"\nAttempting to create resource {local_node_resource}...")
        ray.shutdown()
        ray.init(
            ignore_reinit_error=True,
            resources={local_node_resource: 8}
        )
        resources = ray.cluster_resources()
        if local_node_resource not in resources:
            print(f"✗ Failed to create resource {local_node_resource}")
            return
    
    print(f"✓ Found local node resource: {local_node_resource}")
    print(f"  Available slots: {resources[local_node_resource]}")
    
    # Results tracking
    all_results = []
    
    # Test each task once
    for task_idx, test_task in enumerate(TEST_TASKS):
        task_id = test_task['id'][:8]
        print(f"\n{'='*60}")
        print(f"Testing Task {task_idx + 1}/3: {task_id}")
        print(f"Task: {test_task.get('snapshot', 'unknown')}")
        print("="*60)
        
        # Create 4 workers on local node only
        workers = []
        print("Creating 4 workers on local node...")
        
        for i in range(4):
            worker = SimplifiedEnvWorker.options(
                resources={local_node_resource: 1},
                name=f"worker_{i}_task_{task_idx}"
            ).remote(worker_idx=i)
            
            # Verify worker initialization
            try:
                info = ray.get(worker.get_worker_info.remote(), timeout=10)
                print(f"  ✓ Worker {i} initialized")
                workers.append(worker)
            except Exception as e:
                print(f"  ✗ Worker {i} failed to initialize: {e}")
                workers.append(None)
        
        if not all(workers):
            print("✗ Some workers failed to initialize, skipping this task")
            continue
        
        # Reset all 4 workers with the same task
        print(f"Resetting 4 workers with task {task_id}...")
        start_time = time.time()
        
        reset_futures = [
            worker.reset.remote(test_task) if worker else None
            for worker in workers
        ]
        
        # Wait for results
        success_count = 0
        failed_count = 0
        reset_times = []
        
        for i, future in enumerate(reset_futures):
            if future is None:
                failed_count += 1
                print(f"  ✗ Worker {i}: Not initialized")
                continue
            
            try:
                result = ray.get(future, timeout=60)  # 1 minute timeout per worker
                
                if result.get('success'):
                    reset_time = result.get('reset_time', 0)
                    reset_times.append(reset_time)
                    print(f"  ✓ Worker {i}: Reset successful in {reset_time:.2f}s")
                    success_count += 1
                else:
                    error = result.get('error', 'Unknown error')
                    print(f"  ✗ Worker {i}: Reset failed - {error[:100]}")
                    failed_count += 1
                    
            except Exception as e:
                print(f"  ✗ Worker {i}: Timeout/Exception - {str(e)[:100]}")
                failed_count += 1
        
        total_time = time.time() - start_time
        
        # Task summary
        print(f"\nTask {task_idx + 1} Summary:")
        print(f"  Task ID: {task_id}")
        print(f"  Success: {success_count}/4 ({success_count/4*100:.0f}%)")
        print(f"  Failed: {failed_count}/4")
        print(f"  Total time: {total_time:.2f}s")
        if reset_times:
            avg_reset = sum(reset_times) / len(reset_times)
            print(f"  Avg reset time: {avg_reset:.2f}s")
            print(f"  Min reset time: {min(reset_times):.2f}s")
            print(f"  Max reset time: {max(reset_times):.2f}s")
        
        # Store results
        all_results.append({
            'task_id': task_id,
            'task_idx': task_idx,
            'success': success_count,
            'failed': failed_count,
            'total_time': total_time,
            'reset_times': reset_times
        })
        
        # Cleanup workers
        for worker in workers:
            if worker:
                ray.kill(worker)
        
        # Small delay between tasks
        if task_idx < 2:
            print("\nWaiting 2 seconds before next task...")
            time.sleep(2)
    
    # Final summary
    print("\n" + "="*60)
    print(f"FINAL SUMMARY: Single Node Test (4 Envs on Local Node {local_ip})")
    print("="*60)
    
    for r in all_results:
        status = "✓" if r['success'] == 4 else "⚠️" if r['success'] >= 2 else "✗"
        print(f"Task {r['task_idx'] + 1} ({r['task_id']}): {status} {r['success']}/4 in {r['total_time']:.1f}s")
    
    # Overall statistics
    print("\n" + "-"*60)
    total_success = sum(r['success'] for r in all_results)
    total_attempts = len(all_results) * 4
    total_time = sum(r['total_time'] for r in all_results)
    
    print(f"Total: {total_success}/{total_attempts} successful ({total_success/total_attempts*100:.0f}%)")
    print(f"Total time: {total_time:.1f}s")
    print(f"Average time per task: {total_time/len(all_results):.1f}s")
    
    # Analysis
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)
    
    if total_success == total_attempts:
        print("✓ PERFECT SUCCESS!")
        print("  All 4 environments completed all tasks successfully.")
        print("  This proves the SimplifiedEnvWorker works correctly.")
        print("  The 24-worker issue is likely due to resource contention.")
    elif total_success >= total_attempts * 0.75:
        print("✓ GOOD SUCCESS RATE")
        print("  Most environments completed successfully.")
        print("  Minor issues might be due to timing or resource availability.")
    elif total_success >= total_attempts * 0.5:
        print("⚠️ PARTIAL SUCCESS")
        print("  Some environments are working but not consistently.")
        print("  Check for resource limits or timing issues.")
    else:
        print("✗ LOW SUCCESS RATE")
        print("  Significant issues with environment initialization.")
        print("  This suggests a problem beyond resource contention.")
    
    print("="*60)
    
    return all_results

def main():
    """Main entry point."""
    print("Single Node Environment Test")
    print("Testing 4 environments on local node only")
    print("This isolates the issue from cross-node resource contention")
    print("")
    
    try:
        results = test_single_node_4_envs()
        
        # Return exit code based on success
        if results:
            total_success = sum(r['success'] for r in results)
            total_attempts = len(results) * 4
            success_rate = total_success / total_attempts
            
            if success_rate >= 0.9:
                print("\n✓ Test PASSED with high success rate")
                return 0
            elif success_rate >= 0.5:
                print("\n⚠️ Test PARTIALLY PASSED")
                return 1
            else:
                print("\n✗ Test FAILED with low success rate")
                return 2
        else:
            print("\n✗ Test FAILED - no results")
            return 3
            
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        return 130
    except Exception as e:
        print(f"\n\nTest failed with error: {e}")
        traceback.print_exc()
        return 1
    finally:
        ray.shutdown()

if __name__ == "__main__":
    exit(main())