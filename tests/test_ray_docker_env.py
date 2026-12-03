#!/usr/bin/env python3
"""
Test Ray remote Docker container creation for OSWorld EnvWorker.

This script diagnoses why EnvWorker.__init__ hangs during DesktopEnv creation.

Usage:
    python test_ray_docker_env.py
"""

import os
import sys
import time
import ray
import traceback
from pathlib import Path

# Import Ray runtime utilities
from verl.utils.py_functional import create_python_package_zip

# Add OSWorld to sys.path (same as env_worker.py)
_cwd = os.getcwd()
_osworld_path = os.path.join(_cwd, 'OSWorld')
if os.path.exists(_osworld_path) and _osworld_path not in sys.path:
    sys.path.insert(0, _osworld_path)

from desktop_env.desktop_env import DesktopEnv


def setup_vm_symlink():
    """
    Setup docker_vm_data symlink (same as DockerVMManager._setup_vm_data_directory)

    Creates symlink: ./docker_vm_data -> /usr/src/app/docker_vm_data
    This is critical for Docker containers to find VM images.
    """
    import shutil

    verl_gui_vm_path = "/usr/src/app/docker_vm_data"
    target_path = "./docker_vm_data"

    # Remove existing if present
    if os.path.islink(target_path):
        print(f"  Removing existing symlink: {target_path}")
        os.unlink(target_path)
    elif os.path.exists(target_path):
        print(f"  Removing existing directory: {target_path}")
        shutil.rmtree(target_path)

    # Create symlink if VM path exists
    if os.path.exists(verl_gui_vm_path):
        try:
            os.symlink(verl_gui_vm_path, target_path)
            print(f"  ✅ Created symlink: {target_path} -> {verl_gui_vm_path}")

            # Verify VM images exist
            ubuntu_vm = os.path.join(verl_gui_vm_path, "Ubuntu.qcow2")
            if os.path.exists(ubuntu_vm):
                size_gb = os.path.getsize(ubuntu_vm) / (1024**3)
                print(f"  ✅ Ubuntu VM image found: {size_gb:.2f} GB")
            else:
                print(f"  ⚠️  Ubuntu VM image NOT found at: {ubuntu_vm}")

            return True
        except OSError as e:
            if e.errno == 17:  # File exists (race condition)
                print(f"  ℹ️  Symlink already exists (race condition)")
                return True
            else:
                print(f"  ❌ Failed to create symlink: {e}")
                return False
    else:
        print(f"  ❌ VM source path does not exist: {verl_gui_vm_path}")
        print(f"     You need to download VM images first!")
        return False


def test_local_docker_env():
    """Test 1: Create DesktopEnv locally (no Ray) - baseline test"""
    print("=" * 80)
    print("TEST 1: Local Docker Environment Creation (Baseline)")
    print("=" * 80)

    try:
        print("Step 1.1: Setting up VM symlink...")
        if not setup_vm_symlink():
            print("❌ FAILED: VM symlink setup failed")
            return False

        print("\nStep 1.2: Checking OSWorld path...")
        print(f"  OSWorld path: {_osworld_path}")
        print(f"  Path exists: {os.path.exists(_osworld_path)}")
        print(f"  desktop_env module path: {os.path.dirname(os.path.abspath(__file__))}")

        print("\nStep 1.3: Creating DesktopEnv with same config as EnvWorker...")
        start_time = time.time()

        # New API: No provider_kwargs needed, Docker provider works without privileged mode
        env = DesktopEnv(
            provider_name="docker",
            action_space="pyautogui",
            screen_size=(1920, 1080),
            cache_dir="cache_dirs/cache_test",
            headless=True,
            os_type="Ubuntu",
            require_a11y_tree=False,
            enable_proxy=False,  # Disable proxy for testing
            client_password="password",
        )

        elapsed = time.time() - start_time
        print(f"✅ SUCCESS: DesktopEnv created in {elapsed:.2f}s")

        print("\nStep 1.4: Testing env.reset()...")
        test_task = {
            "id": "test-local",
            "instruction": "Test task",
            "config": [],
            "evaluator": {"func": "check_include_exclude", "result": {"type": "vm_command_line", "command": "echo test"}}
        }

        start_time = time.time()
        obs = env.reset(test_task)
        elapsed = time.time() - start_time
        print(f"✅ SUCCESS: env.reset() completed in {elapsed:.2f}s")
        print(f"  Screenshot size: {len(obs.get('screenshot', b''))} bytes")

        return True

    except Exception as e:
        print(f"❌ FAILED: {e}")
        print(traceback.format_exc())
        return False


def get_docker_node_labels():
    """Get list of Docker-enabled node resource labels (same as env_worker_pool.py)"""
    import re
    all_resources = ray.cluster_resources().keys()
    docker_node_labels = [
        r for r in all_resources
        if re.match(r"^docker:\d+\.\d+\.\d+\.\d+$", r)
    ]
    return docker_node_labels


@ray.remote(num_cpus=1)
def test_ray_remote_docker_env(worker_idx=0, timeout=120):
    """Test 2: Create DesktopEnv via Ray remote (same as EnvWorker)"""
    import os
    import sys
    import time
    import traceback
    import socket

    # Add OSWorld to sys.path (Ray worker)
    _cwd = os.getcwd()
    _osworld_path = os.path.join(_cwd, 'OSWorld')
    if os.path.exists(_osworld_path) and _osworld_path not in sys.path:
        sys.path.insert(0, _osworld_path)

    from desktop_env.desktop_env import DesktopEnv

    result = {
        "worker_idx": worker_idx,
        "success": False,
        "error": None,
        "elapsed_time": None,
        "stage": None,
        "pwd": os.getcwd(),
        "osworld_path": _osworld_path,
        "osworld_exists": os.path.exists(_osworld_path),
        "node_ip": socket.gethostbyname(socket.gethostname()),
    }

    try:
        # CRITICAL: Setup VM symlink before any Docker operations
        result["stage"] = "vm_symlink_setup"
        print(f"[Worker {worker_idx}] Step 2.1: Finding VM images...")

        import shutil
        import subprocess

        # Check common VM image locations
        vm_search_paths = [
            os.environ.get("DOCKER_VM_DATA_DIR", ""),
            "/usr/src/app/docker_vm_data",
            "./OSWorld/docker_vm_data",
            os.path.join(_cwd, "OSWorld", "docker_vm_data"),
        ]
        vm_search_paths = [p for p in vm_search_paths if p]

        # Diagnostic: Show what's in common paths
        print(f"  Diagnostic: Checking VM image locations...")
        for path in ["/usr/src/app", _cwd]:
            if os.path.exists(path):
                try:
                    items = os.listdir(path)
                    print(f"    {path}: {items[:5]}")  # Show first 5 items
                except Exception as e:
                    print(f"    {path}: Cannot list ({e})")
            else:
                print(f"    {path}: Does not exist")

        # Find actual VM image location
        verl_gui_vm_path = None
        for path in vm_search_paths:
            if os.path.exists(path):
                # Check if Ubuntu.qcow2 exists in this path
                ubuntu_vm = os.path.join(path, "Ubuntu.qcow2")
                if os.path.exists(ubuntu_vm):
                    verl_gui_vm_path = path
                    size_gb = os.path.getsize(ubuntu_vm) / (1024**3)
                    print(f"  ✅ Found VM images at: {path}")
                    print(f"     Ubuntu.qcow2 size: {size_gb:.2f} GB")
                    break

        if not verl_gui_vm_path:
            # Couldn't find VM images - try to search
            print(f"  ⚠️  VM images not found in standard locations")
            print(f"     Searching for Ubuntu.qcow2...")
            try:
                find_result = subprocess.run(
                    ["find", _cwd, "/usr/src/app", "-name", "Ubuntu.qcow2", "-type", "f"],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                if find_result.stdout.strip():
                    found_paths = find_result.stdout.strip().split('\n')
                    print(f"     Found at: {found_paths}")
                    # Use parent directory of first match
                    verl_gui_vm_path = os.path.dirname(found_paths[0])
                else:
                    print(f"     Ubuntu.qcow2 not found anywhere!")
            except Exception as e:
                print(f"     Search failed: {e}")

            if not verl_gui_vm_path:
                result["error"] = "VM images not found in any standard location"
                print(f"  ❌ {result['error']}")
                print(f"     Searched paths: {vm_search_paths}")
                return result

        # Create symlink
        target_path = "./docker_vm_data"

        if os.path.islink(target_path):
            os.unlink(target_path)
        elif os.path.exists(target_path):
            shutil.rmtree(target_path)

        try:
            os.symlink(verl_gui_vm_path, target_path)
            print(f"  ✅ Symlink created: {target_path} -> {verl_gui_vm_path}")
        except OSError as e:
            if e.errno != 17:  # Ignore "file exists" race condition
                result["error"] = f"Symlink creation failed: {e}"
                return result
            else:
                print(f"  ℹ️  Symlink already exists (race condition)")

        result["vm_path"] = verl_gui_vm_path

        result["stage"] = "environment_check"
        print(f"\n[Worker {worker_idx}] Step 2.2: Checking Ray worker environment...")
        print(f"  PWD: {os.getcwd()}")
        print(f"  OSWorld path: {_osworld_path}")
        print(f"  OSWorld exists: {os.path.exists(_osworld_path)}")
        print(f"  sys.path: {sys.path[:3]}")

        result["stage"] = "docker_check"
        print(f"\n[Worker {worker_idx}] Step 2.3: Checking Docker access...")
        import subprocess
        docker_ps = subprocess.run(["docker", "ps"], capture_output=True, text=True, timeout=10)
        print(f"  Docker accessible: {docker_ps.returncode == 0}")
        if docker_ps.returncode != 0:
            print(f"  Docker error: {docker_ps.stderr}")
            result["error"] = f"Docker not accessible: {docker_ps.stderr}"
            return result

        result["stage"] = "desktop_env_creation"
        print(f"\n[Worker {worker_idx}] Step 2.4: Creating DesktopEnv (timeout={timeout}s)...")
        start_time = time.time()

        # New API: No provider_kwargs needed, Docker provider works without privileged mode
        env = DesktopEnv(
            provider_name="docker",
            action_space="pyautogui",
            screen_size=(1920, 1080),
            cache_dir=f"cache_dirs/cache_{worker_idx % 8}",
            headless=True,
            os_type="Ubuntu",
            require_a11y_tree=False,
            enable_proxy=False,  # Disable proxy for testing
            client_password="password",
        )

        elapsed = time.time() - start_time
        result["elapsed_time"] = elapsed
        print(f"✅ [Worker {worker_idx}] SUCCESS: DesktopEnv created in {elapsed:.2f}s")

        result["stage"] = "env_reset"
        print(f"\n[Worker {worker_idx}] Step 2.5: Testing env.reset()...")
        test_task = {
            "id": f"test-ray-{worker_idx}",
            "instruction": "Test task",
            "config": [],
            "evaluator": {"func": "check_include_exclude", "result": {"type": "vm_command_line", "command": "echo test"}}
        }

        start_time = time.time()
        obs = env.reset(test_task)
        elapsed = time.time() - start_time
        print(f"✅ [Worker {worker_idx}] SUCCESS: env.reset() completed in {elapsed:.2f}s")

        result["success"] = True
        result["stage"] = "completed"
        return result

    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        print(f"❌ [Worker {worker_idx}] FAILED at stage '{result['stage']}': {e}")
        print(traceback.format_exc())
        return result


def test_ray_multiple_workers(num_workers=4, timeout=180):
    """Test 3: Create multiple EnvWorkers in parallel (realistic scenario)"""
    print("\n" + "=" * 80)
    print(f"TEST 3: Ray Remote Multiple Workers ({num_workers} workers in parallel)")
    print("=" * 80)

    try:
        print(f"\nStep 3.1: Finding Docker-enabled nodes...")
        docker_node_labels = get_docker_node_labels()

        if not docker_node_labels:
            print("❌ ERROR: No Docker-enabled nodes found!")
            print("   Make sure Ray nodes started with: --resources='{\"docker:NODE_IP\": 8}'")
            return False

        print(f"  Found {len(docker_node_labels)} Docker nodes: {docker_node_labels[:5]}...")

        # Calculate actual capacity
        total_capacity = len(docker_node_labels) * 8  # Each node has 8 capacity
        print(f"  Total Docker resource capacity: {total_capacity}")

        if num_workers > total_capacity:
            print(f"⚠️  WARNING: Requesting {num_workers} workers but only {total_capacity} capacity!")
            print(f"   This will cause resource starvation!")

        print(f"\nStep 3.2: Launching {num_workers} Ray remote workers with Docker resources...")
        futures = []
        start_time = time.time()

        for i in range(num_workers):
            # Round-robin assignment to Docker nodes (SAME AS env_worker_pool.py)
            node_label = docker_node_labels[i % len(docker_node_labels)]

            future = test_ray_remote_docker_env.options(
                resources={node_label: 1},  # Request Docker resource on specific node
                name=f"test_env_worker_{i}"
            ).remote(worker_idx=i, timeout=timeout)

            futures.append(future)

            if i < 5 or i % 50 == 0:  # Print first 5, then every 50th
                print(f"  Launched worker {i} on {node_label}")

        print(f"\nStep 3.2: Waiting for workers to complete (timeout={timeout}s)...")
        print("  (This is where the actual EnvWorker creation hangs)")

        # Wait with timeout
        ready_futures, remaining_futures = ray.wait(futures, num_returns=len(futures), timeout=timeout)

        elapsed_total = time.time() - start_time

        print(f"\nStep 3.3: Collecting results...")
        print(f"  Completed workers: {len(ready_futures)}/{num_workers}")
        print(f"  Stuck workers: {len(remaining_futures)}/{num_workers}")
        print(f"  Total elapsed: {elapsed_total:.2f}s")

        # Get results from completed workers
        results = []
        for future in ready_futures:
            try:
                result = ray.get(future, timeout=5)
                results.append(result)
            except Exception as e:
                print(f"  Error getting result: {e}")

        # Analyze results
        print(f"\n{'=' * 80}")
        print("RESULTS ANALYSIS:")
        print(f"{'=' * 80}")

        success_count = sum(1 for r in results if r.get("success"))
        print(f"✅ Successful workers: {success_count}/{len(results)}")

        for r in results:
            status = "✅ SUCCESS" if r.get("success") else "❌ FAILED"
            print(f"\nWorker {r['worker_idx']}: {status}")
            print(f"  Node IP: {r.get('node_ip', 'N/A')}")
            print(f"  Stage: {r.get('stage', 'unknown')}")
            print(f"  Elapsed: {r.get('elapsed_time', 'N/A')}s")
            print(f"  PWD: {r.get('pwd', 'N/A')}")
            print(f"  OSWorld exists: {r.get('osworld_exists', 'N/A')}")
            if r.get("error"):
                print(f"  Error: {r['error']}")

        if len(remaining_futures) > 0:
            print(f"\n⚠️  WARNING: {len(remaining_futures)} workers did NOT complete within {timeout}s")
            print("   This matches the production hang behavior!")
            print("   Likely causes:")
            print("   1. Docker daemon overwhelmed by parallel container creation")
            print("   2. Resource exhaustion (file descriptors, memory)")
            print("   3. Docker network/storage contention")
            print("   4. Ray scheduling issues")

        return success_count == num_workers

    except Exception as e:
        print(f"❌ TEST 3 FAILED: {e}")
        print(traceback.format_exc())
        return False


def main():
    print("OSWorld EnvWorker Ray Remote Docker Test Suite")
    print("=" * 80)
    print(f"Current directory: {os.getcwd()}")
    print(f"OSWorld path: {_osworld_path}")
    print(f"OSWorld exists: {os.path.exists(_osworld_path)}")
    print()

    # Initialize Ray
    print("\n" + "=" * 80)
    print("Initializing Ray...")
    print("=" * 80)

    if not ray.is_initialized():
        try:
            # Create the zip package (same as rollout_cluster_entry.py)
            print("Creating Python package zip for Ray runtime_env...")
            zip_path = create_python_package_zip()
            print(f"  ✅ Zip created: {zip_path}")

            print("\nInitializing Ray with runtime_env...")
            ray.init(
                address="auto",
                runtime_env={
                    "working_dir": zip_path,
                    "env_vars": {
                        "TOKENIZERS_PARALLELISM": "true",
                        "NCCL_DEBUG": "WARN",
                        "PYTHONWARNINGS": "ignore::FutureWarning"
                    }
                }
            )
            print("✅ Ray initialized successfully with working_dir runtime_env")

            # Verify Ray environment (same as rollout_cluster_entry.py)
            print("\n🔍 Verifying Ray worker environment...")

            @ray.remote
            def verify_ray_environment():
                import os
                import sys
                info = {
                    'PWD': os.getcwd(),
                    'PWD_starts_with_/tmp/ray': os.getcwd().startswith('/tmp/ray'),
                    'OSWorld_exists_in_pwd': os.path.exists(os.path.join(os.getcwd(), 'OSWorld')),
                    'sys.path[0]': sys.path[0] if sys.path else 'EMPTY',
                    'PYTHONWARNINGS': os.environ.get('PYTHONWARNINGS', 'NOT SET'),
                }
                return info

            env_info = ray.get(verify_ray_environment.remote())
            for key, value in env_info.items():
                status = "✅" if ("starts_with" in key and value) or ("exists" in key and value) else "ℹ️"
                print(f"  {status} {key}: {value}")

            if not env_info.get('PWD_starts_with_/tmp/ray'):
                print("\n❌ ERROR: Ray workers are NOT running from /tmp/ray!")
                print("   This will cause the assertion failure in DockerVMManager.")
                return

            print()

        except Exception as e:
            print(f"❌ Ray initialization failed: {e}")
            print("   Make sure Ray cluster is running:")
            print("   ray start --head")
            return

    # Test 2: Single Ray remote worker
    print("\n🔬 Running TEST 2: Single Ray Remote Worker...")
    print("=" * 80)

    try:
        future = test_ray_remote_docker_env.remote(worker_idx=0, timeout=120)
        result = ray.get(future, timeout=150)

        if result["success"]:
            print("\n✅ TEST 2 PASSED - Single Ray remote worker succeeded!")
        else:
            print(f"\n❌ TEST 2 FAILED - Stage: {result['stage']}, Error: {result['error']}")
            return

    except Exception as e:
        print(f"\n❌ TEST 2 FAILED with exception: {e}")
        print(traceback.format_exc())
        return

    # Test 3: Multiple parallel workers (realistic scenario)
    print("\n🔬 Running TEST 3: Multiple Parallel Workers...")
    time.sleep(2)  # Brief pause before stress test

    # Get actual cluster capacity
    docker_nodes = get_docker_node_labels()
    total_capacity = len(docker_nodes) * 8

    print(f"\nCluster info:")
    print(f"  Docker nodes: {len(docker_nodes)}")
    print(f"  Total capacity: {total_capacity}")

    # Test with realistic production numbers
    # Start small, then test actual production values
    test_counts = [8, 32, 64, 128, min(total_capacity, 240), 256]  # Gradually increase

    for num_workers in test_counts:
        print(f"\n{'=' * 80}")
        print(f"Testing with {num_workers} workers...")
        print(f"{'=' * 80}")

        success = test_ray_multiple_workers(num_workers=num_workers, timeout=180)

        if not success:
            print(f"\n❌ FAILED at {num_workers} workers - this is your bottleneck!")
            print(f"   System can handle <{num_workers} parallel Docker container creations")
            break
        else:
            print(f"\n✅ PASSED with {num_workers} workers!")
            time.sleep(5)  # Let Docker settle before next test

    print("\n" + "=" * 80)
    print("TEST SUITE COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
