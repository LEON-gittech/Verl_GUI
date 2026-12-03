#!/usr/bin/env python3
"""
Test if EnvWorker can be imported on remote Ray workers.
This simulates what the actual rollout cluster does.
"""

import ray
from omegaconf import OmegaConf
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verl.utils.py_functional import create_python_package_zip


@ray.remote
def test_import_env_worker():
    """Try to import EnvWorker class on remote worker"""
    import os
    import sys

    result = {
        'hostname': os.uname().nodename,
        'cwd': os.getcwd(),
        'sys.path[0:3]': sys.path[:3],
    }

    # Check OSWorld
    cwd = os.getcwd()
    osworld_path = os.path.join(cwd, 'OSWorld')
    result['osworld_exists'] = os.path.exists(osworld_path)

    # Try to import the env_worker module
    try:
        from verl.workers.env.env_worker import EnvWorker
        result['env_worker_import'] = 'SUCCESS'
        result['env_worker_class'] = str(EnvWorker)
    except Exception as e:
        result['env_worker_import'] = f'FAILED: {type(e).__name__}: {str(e)}'

        # Get full traceback
        import traceback
        result['traceback'] = traceback.format_exc()

    return result


def main():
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
    print("TESTING ENV_WORKER IMPORT ON REMOTE WORKERS")
    print("="*80 + "\n")

    # Test on multiple workers
    num_tests = 5
    print(f"Testing EnvWorker import on {num_tests} workers...\n")

    futures = [test_import_env_worker.remote() for _ in range(num_tests)]
    results = ray.get(futures)

    # Display results
    for i, result in enumerate(results):
        print(f"\n{'='*80}")
        print(f"Worker {i+1}: {result['hostname']}")
        print(f"{'='*80}")
        print(f"CWD: {result['cwd']}")
        print(f"sys.path[0:3]: {result['sys.path[0:3]']}")
        print(f"OSWorld exists: {result['osworld_exists']}")
        print(f"\nEnvWorker import: {result['env_worker_import']}")

        if 'FAILED' in result['env_worker_import']:
            print(f"\nFull traceback:")
            print(result.get('traceback', 'No traceback available'))

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    success_count = sum(1 for r in results if 'SUCCESS' in r['env_worker_import'])
    print(f"\nSuccessful imports: {success_count}/{len(results)}")

    if success_count == len(results):
        print("\n✅ All workers can import EnvWorker!")
    else:
        print(f"\n❌ {len(results) - success_count}/{len(results)} workers FAILED to import EnvWorker")
        print("\nThis is the same error you're seeing in the rollout cluster.")


if __name__ == "__main__":
    main()
