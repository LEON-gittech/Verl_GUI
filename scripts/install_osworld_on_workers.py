#!/usr/bin/env python3
"""
Install OSWorld package on all Ray worker nodes.
This script creates a zip package and uploads it to Ray workers,
then installs OSWorld from the Ray working directory.
"""

import argparse
import os
import subprocess
import sys
import re
import ray
from verl.utils.py_functional import create_python_package_zip


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Install OSWorld package on all Ray worker nodes with Docker resources.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full installation on all Docker-enabled workers
  python scripts/install_osworld_on_workers.py

  # Quick update (re-register package without reinstalling dependencies)
  python scripts/install_osworld_on_workers.py --update-only

  # Connect to specific Ray cluster
  python scripts/install_osworld_on_workers.py --ray-address 127.0.0.1:6379

  # Combine options
  python scripts/install_osworld_on_workers.py --ray-address auto --update-only

Notes:
  - Full installation includes: OSWorld, tensordict, vllm, transformers, torch, etc.
  - Update-only mode only re-registers the desktop_env package (much faster)
  - Use update-only when dependencies are already installed but code changed
        """
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default="auto",
        help="Ray cluster address to connect to (default: auto)"
    )
    parser.add_argument(
        "--update-only",
        action="store_true",
        help="Only update desktop_env package reference without reinstalling dependencies. "
             "Use this when dependencies are pre-installed and you only need to sync code changes."
    )
    return parser.parse_args()


@ray.remote
def install_osworld_on_worker(update_only=False):
    """
    Install OSWorld as editable package on this worker.
    Uses os.getcwd() to find Ray's working_dir where the code was extracted.

    Args:
        update_only: If True, only updates the desktop_env package reference without
                     reinstalling dependencies. Requires dependencies to be pre-installed.
    """
    import os
    import subprocess

    result = {
        'hostname': subprocess.check_output(['hostname']).decode().strip(),
        'cwd': os.getcwd(),
        'success': False,
        'output': '',
        'error': '',
        'osworld_path': None,
        'update_only': update_only
    }

    try:
        # Get current working directory - this is Ray's working_dir
        ray_working_dir = os.getcwd()

        # OSWorld should be in the working directory
        osworld_path = os.path.join(ray_working_dir, 'OSWorld')
        result['osworld_path'] = osworld_path

        if not os.path.exists(osworld_path):
            result['error'] = f'OSWorld directory not found at {osworld_path}'
            result['error'] += f'\nCurrent directory: {ray_working_dir}'
            result['error'] += f'\nDirectory contents: {os.listdir(ray_working_dir)}'
            return result

        # Choose installation command based on update_only flag
        if update_only:
            # Only update desktop_env package reference (minimal setup.py with no dependencies)
            cmd = f"source /opt/conda/etc/profile.d/conda.sh && conda activate osworld && cd {osworld_path} && pip install --no-deps -e ."
            timeout = 60  # 1 minute should be enough for package registration only
        else:
            # Full installation with dependencies
            # Use --root-user-action=ignore to suppress root user warning
            cmd = f"source /opt/conda/etc/profile.d/conda.sh && conda activate osworld && cd {osworld_path} && pip install -e . && pip install --root-user-action=ignore tensordict==0.10.0 vllm==0.8.3 transformers==4.52.4 torch==2.6.0 torchvision torchaudio numpy==1.26.* qwen_vl_utils"
            timeout = 300  # 5 minutes timeout

        proc = subprocess.run(
            cmd,
            shell=True,
            executable='/bin/bash',
            capture_output=True,
            text=True,
            timeout=timeout
        )

        result['output'] = proc.stdout
        result['stderr'] = proc.stderr  # Keep stderr for debugging but don't treat warnings as errors
        result['returncode'] = proc.returncode
        # Success is determined by return code only, not stderr content
        result['success'] = (proc.returncode == 0)

        if result['success']:
            # Verify installation
            try:
                import desktop_env
                result['desktop_env_location'] = desktop_env.__file__ if hasattr(desktop_env, '__file__') else 'unknown'
                result['verification'] = 'SUCCESS - desktop_env importable'
            except ImportError as e:
                result['verification'] = f'FAILED - Cannot import desktop_env: {e}'
                result['success'] = False

    except subprocess.TimeoutExpired:
        result['error'] = f'Installation timeout (>{timeout//60} minutes)'
    except Exception as e:
        result['error'] = f'Exception: {type(e).__name__}: {str(e)}'

    return result


def get_docker_node_labels():
    """Get list of Docker-enabled node resource labels."""
    all_resources = ray.cluster_resources().keys()
    docker_node_labels = [
        r for r in all_resources
        if re.match(r"^docker:\d+\.\d+\.\d+\.\d+$", r)
    ]
    return docker_node_labels


def main():
    """Install OSWorld on all Ray worker nodes with docker resources."""

    args = parse_args()
    ray_address = args.ray_address
    update_only = args.update_only

    print("\n" + "="*80)
    if update_only:
        print("UPDATING DESKTOP_ENV PACKAGE REFERENCE ON RAY WORKER NODES")
        print("(Dependencies will NOT be reinstalled)")
    else:
        print("INSTALLING OSWORLD ON RAY WORKER NODES")
        print("(Full installation with dependencies)")
    print("="*80 + "\n")

    # Step 1: Create the zip package with latest code
    print("📦 Creating Python package zip with latest code...")
    zip_path = create_python_package_zip()
    print(f"✓ Package created: {zip_path}\n")

    # Step 2: Connect to Ray cluster with the zip as working_dir
    if not ray.is_initialized():
        print(f"Connecting to Ray cluster at: {ray_address}")
        print(f"Uploading code package to all workers...\n")
        ray.init(
            address=ray_address,
            runtime_env={
                "working_dir": zip_path,
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                }
            }
        )

    # Step 3: Verify Ray environment
    print("🔍 Verifying Ray environment on workers...")

    @ray.remote
    def verify_ray_environment():
        import os
        import sys
        info = {
            'hostname': subprocess.check_output(['hostname']).decode().strip(),
            'pwd': os.getcwd(),
            'OSWorld_exists': os.path.exists(os.path.join(os.getcwd(), 'OSWorld')),
            'sys.path[0]': sys.path[0] if sys.path else 'EMPTY',
            'dir_contents': os.listdir(os.getcwd())[:10]  # First 10 items
        }
        return info

    env_info = ray.get(verify_ray_environment.remote())
    print("  Environment info:")
    for key, value in env_info.items():
        print(f"    {key}: {value}")
    print()

    # Step 4: Get Docker-enabled nodes
    docker_nodes = get_docker_node_labels()

    if not docker_nodes:
        print("❌ No Docker-enabled nodes found!")
        print("   Make sure Ray workers have docker resources configured.")
        return 1

    print(f"Found {len(docker_nodes)} Docker-enabled nodes:")
    for node in docker_nodes:
        print(f"  - {node}")
    print()

    # Step 5: Schedule one installation task per Docker node
    if update_only:
        print(f"Scheduling update on {len(docker_nodes)} nodes...\n")
    else:
        print(f"Scheduling installation on {len(docker_nodes)} nodes...\n")

    futures = []
    for node_label in docker_nodes:
        # Schedule task on specific node
        future = install_osworld_on_worker.options(
            resources={node_label: 1}
        ).remote(update_only=update_only)
        futures.append(future)

    # Step 6: Wait for all installations to complete
    if update_only:
        print("Updating desktop_env package reference (this should be quick)...\n")
    else:
        print("Installing OSWorld (this may take 2-3 minutes per node)...\n")
    results = ray.get(futures)

    # Step 7: Display results
    print("="*80)
    if update_only:
        print("UPDATE RESULTS")
    else:
        print("INSTALLATION RESULTS")
    print("="*80 + "\n")

    success_count = 0
    for i, result in enumerate(results):
        print(f"{'='*80}")
        print(f"Node {i+1}: {result['hostname']}")
        print(f"{'='*80}")
        print(f"Working directory: {result['cwd']}")
        print(f"OSWorld path: {result.get('osworld_path', 'N/A')}")
        print(f"Mode: {'UPDATE ONLY' if result.get('update_only') else 'FULL INSTALLATION'}")
        print(f"Status: {'✅ SUCCESS' if result['success'] else '❌ FAILED'}")

        if result['success']:
            success_count += 1
            print(f"Verification: {result.get('verification', 'N/A')}")
            if 'desktop_env_location' in result:
                print(f"desktop_env location: {result['desktop_env_location']}")
            # Show stderr warnings even on success (for debugging)
            if result.get('stderr'):
                print(f"\nWarnings:\n{result['stderr'][-300:]}")
        else:
            # Show error message (from early failures like directory not found)
            if result.get('error'):
                print(f"\n❌ Error: {result['error']}")
            # Show return code
            if 'returncode' in result:
                print(f"Return code: {result['returncode']}")
            if result.get('output'):
                print(f"\nOutput (last 500 chars):\n{result['output'][-500:]}")
            if result.get('stderr'):
                print(f"\nStderr (last 500 chars):\n{result['stderr'][-500:]}")
        print()

    # Step 8: Summary
    print("="*80)
    print("SUMMARY")
    print("="*80)
    if update_only:
        print(f"\nSuccessful updates: {success_count}/{len(results)}")
    else:
        print(f"\nSuccessful installations: {success_count}/{len(results)}")

    if success_count == len(results):
        if update_only:
            print("\n✅ desktop_env package reference successfully updated on all worker nodes!")
            print("\nNext steps:")
            print("  1. The workers now reference the latest OSWorld code")
            print("  2. Dependencies were NOT reinstalled (using existing environment)")
            print("  3. Run your rollout cluster script")
            print("  4. EnvWorkers should now use the updated code")
        else:
            print("\n✅ OSWorld successfully installed on all worker nodes!")
            print("\nNext steps:")
            print("  1. The workers now have the latest OSWorld code")
            print("  2. Run your rollout cluster script")
            print("  3. EnvWorkers should now use the updated code")
    else:
        if update_only:
            print(f"\n⚠️  Update failed on {len(results) - success_count} nodes")
        else:
            print(f"\n⚠️  Installation failed on {len(results) - success_count} nodes")
        print("   Please check the errors above and retry")

    print("\n" + "="*80 + "\n")

    return 0 if success_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
