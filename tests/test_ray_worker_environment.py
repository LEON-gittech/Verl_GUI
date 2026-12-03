#!/usr/bin/env python3
"""
Test script to verify what Ray workers can access.
This helps debug import issues on remote nodes.
"""

import os
import sys
import ray
from omegaconf import OmegaConf

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.utils.py_functional import create_python_package_zip


@ray.remote
def check_worker_environment():
    """Run on remote worker to check what's available"""
    import os
    import sys

    info = {
        'hostname': os.uname().nodename,
        'cwd': os.getcwd(),
        'sys.path[0:5]': sys.path[:5],
    }

    # Check if OSWorld exists
    cwd = os.getcwd()
    osworld_path = os.path.join(cwd, 'OSWorld')
    info['osworld_path'] = osworld_path
    info['osworld_exists'] = os.path.exists(osworld_path)

    if os.path.exists(osworld_path):
        info['osworld_contents'] = os.listdir(osworld_path)[:10]

        desktop_env_path = os.path.join(osworld_path, 'desktop_env')
        info['desktop_env_exists'] = os.path.exists(desktop_env_path)

        if os.path.exists(desktop_env_path):
            info['desktop_env_contents'] = os.listdir(desktop_env_path)[:10]

            # Check for __init__.py
            init_py = os.path.join(desktop_env_path, '__init__.py')
            info['desktop_env_has_init'] = os.path.exists(init_py)
    else:
        info['osworld_in_sys_path'] = osworld_path in sys.path
        # Check what directories ARE in cwd
        info['cwd_contents'] = os.listdir(cwd)[:20]

    # Try to import desktop_env
    info['import_test'] = {}

    # Test 1: Direct import (should fail)
    try:
        import desktop_env
        info['import_test']['direct_import'] = 'SUCCESS'
    except Exception as e:
        info['import_test']['direct_import'] = f'FAILED: {type(e).__name__}: {str(e)}'

    # Test 2: After adding OSWorld to sys.path
    if os.path.exists(osworld_path) and osworld_path not in sys.path:
        sys.path.insert(0, osworld_path)
        info['sys_path_modified'] = True
        info['new_sys_path[0:3]'] = sys.path[:3]

        try:
            # Clear any previous import attempt
            if 'desktop_env' in sys.modules:
                del sys.modules['desktop_env']

            import desktop_env
            info['import_test']['after_sys_path_fix'] = 'SUCCESS'

            # Try to import DesktopEnv class
            from desktop_env.desktop_env import DesktopEnv
            info['import_test']['import_desktop_env_class'] = 'SUCCESS'
        except Exception as e:
            info['import_test']['after_sys_path_fix'] = f'FAILED: {type(e).__name__}: {str(e)}'
    else:
        info['sys_path_modified'] = False
        info['reason'] = 'osworld_path does not exist' if not os.path.exists(osworld_path) else 'already in sys.path'

    return info


def main():
    """Run environment check on all Ray workers"""

    # Load configuration
    cli_args = OmegaConf.from_cli()
    ray_address = cli_args.pop("ray_address", "auto")

    # Create the zip package
    zip_path = create_python_package_zip()

    # Initialize Ray with same config as rollout_cluster_entry.py
    if not ray.is_initialized():
        print("Initializing Ray...")
        print(f"Ray address: {ray_address}")
        ray.init(
            address=ray_address,
            runtime_env={
                "working_dir": zip_path,
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "VLLM_USE_V1": "0"
                },
                "eager_install": True,
            }
        )

    print("\n" + "="*80)
    print("CHECKING RAY WORKER ENVIRONMENTS")
    print("="*80 + "\n")

    # Get cluster resources to know how many nodes
    cluster_resources = ray.cluster_resources()
    print(f"Cluster resources: {list(cluster_resources.keys())}\n")

    # Run check on multiple workers (distributed across nodes)
    num_checks = 5
    print(f"Running environment checks on {num_checks} workers...\n")

    futures = [check_worker_environment.remote() for _ in range(num_checks)]
    results = ray.get(futures)

    # Analyze results
    print("="*80)
    print("RESULTS")
    print("="*80 + "\n")

    for i, result in enumerate(results):
        print(f"\n--- Worker {i+1}: {result['hostname']} ---")
        print(f"CWD: {result['cwd']}")
        print(f"sys.path[0:5]: {result['sys.path[0:5]']}")
        print(f"\nOSWorld path: {result['osworld_path']}")
        print(f"OSWorld exists: {result['osworld_exists']}")

        if result['osworld_exists']:
            print(f"OSWorld contents (first 10): {result.get('osworld_contents', [])}")
            print(f"desktop_env exists: {result.get('desktop_env_exists', False)}")
            if result.get('desktop_env_exists'):
                print(f"desktop_env contents (first 10): {result.get('desktop_env_contents', [])}")
                print(f"desktop_env has __init__.py: {result.get('desktop_env_has_init', False)}")
        else:
            print(f"CWD contents (first 20): {result.get('cwd_contents', [])}")
            print(f"OSWorld in sys.path: {result.get('osworld_in_sys_path', False)}")

        print(f"\nImport tests:")
        for test_name, test_result in result['import_test'].items():
            print(f"  {test_name}: {test_result}")

        if result.get('sys_path_modified'):
            print(f"\nAfter sys.path modification:")
            print(f"  New sys.path[0:3]: {result.get('new_sys_path[0:3]', [])}")
        else:
            print(f"\nsys.path NOT modified: {result.get('reason', 'unknown reason')}")

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    unique_hostnames = set(r['hostname'] for r in results)
    print(f"\nTested {len(results)} workers across {len(unique_hostnames)} nodes:")
    for hostname in unique_hostnames:
        print(f"  - {hostname}")

    # Check success rates
    osworld_exists_count = sum(1 for r in results if r['osworld_exists'])
    desktop_env_exists_count = sum(1 for r in results if r.get('desktop_env_exists', False))
    import_success_count = sum(1 for r in results if 'SUCCESS' in r['import_test'].get('after_sys_path_fix', ''))

    print(f"\nOSWorld directory exists: {osworld_exists_count}/{len(results)} workers")
    print(f"desktop_env directory exists: {desktop_env_exists_count}/{len(results)} workers")
    print(f"Import successful after sys.path fix: {import_success_count}/{len(results)} workers")

    if import_success_count == len(results):
        print("\n✅ All workers can successfully import desktop_env!")
    elif import_success_count > 0:
        print(f"\n⚠️  Only {import_success_count}/{len(results)} workers can import desktop_env")
    else:
        print("\n❌ No workers can import desktop_env - investigation needed!")

    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
