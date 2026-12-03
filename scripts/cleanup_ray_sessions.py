#!/usr/bin/env python3
"""
Clean up Ray session directories on all cluster nodes.
This helps ensure workers use fresh code without cached .pyc files.
"""

import argparse
import subprocess
import sys
import ray


@ray.remote
def cleanup_ray_sessions_on_node():
    """Execute cleanup on a remote Ray worker node."""
    import subprocess
    import os

    hostname = os.uname().nodename
    result = {
        'hostname': hostname,
        'success': False,
        'message': '',
        'sessions_found': []
    }

    try:
        # List existing sessions
        list_cmd = "ls -d /tmp/ray/session_* 2>/dev/null || echo 'No sessions found'"
        list_result = subprocess.run(
            list_cmd,
            shell=True,
            capture_output=True,
            text=True
        )

        if list_result.stdout.strip() != 'No sessions found':
            result['sessions_found'] = list_result.stdout.strip().split('\n')

            # Remove sessions
            cleanup_cmd = "rm -rf /tmp/ray/session_*"
            cleanup_result = subprocess.run(
                cleanup_cmd,
                shell=True,
                capture_output=True,
                text=True
            )

            if cleanup_result.returncode == 0:
                result['success'] = True
                result['message'] = f"Cleaned up {len(result['sessions_found'])} session(s)"
            else:
                result['message'] = f"Cleanup failed: {cleanup_result.stderr}"
        else:
            result['success'] = True
            result['message'] = "No sessions to clean up"

    except Exception as e:
        result['message'] = f"Error: {str(e)}"

    return result


def cleanup_local_node():
    """Clean up Ray sessions on the local (entry) node."""
    print("\n🧹 Cleaning up local node...")

    try:
        # List existing sessions
        list_cmd = "ls -d /tmp/ray/session_* 2>/dev/null || echo 'No sessions found'"
        list_result = subprocess.run(
            list_cmd,
            shell=True,
            capture_output=True,
            text=True
        )

        if list_result.stdout.strip() != 'No sessions found':
            sessions = list_result.stdout.strip().split('\n')
            print(f"  Found {len(sessions)} session(s) to clean:")
            for session in sessions:
                print(f"    - {session}")

            # Remove sessions
            cleanup_cmd = "rm -rf /tmp/ray/session_*"
            cleanup_result = subprocess.run(
                cleanup_cmd,
                shell=True,
                capture_output=True,
                text=True
            )

            if cleanup_result.returncode == 0:
                print(f"  ✅ Cleaned up {len(sessions)} session(s) on local node")
                return True
            else:
                print(f"  ❌ Cleanup failed: {cleanup_result.stderr}")
                return False
        else:
            print("  ✅ No sessions to clean up on local node")
            return True

    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Clean up Ray session directories on all cluster nodes"
    )
    parser.add_argument(
        "--ray-address",
        type=str,
        default="auto",
        help="Ray cluster address (default: auto)"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=10,
        help="Number of workers to dispatch (should cover all nodes, default: 10)"
    )
    parser.add_argument(
        "--skip-local",
        action="store_true",
        help="Skip cleaning up local node"
    )

    args = parser.parse_args()

    print("="*80)
    print("RAY SESSION CLEANUP UTILITY")
    print("="*80)

    # Clean up local node first (unless skipped)
    if not args.skip_local:
        local_success = cleanup_local_node()
        if not local_success:
            print("\n⚠️  Warning: Local node cleanup failed, but continuing with remote nodes...")

    # Connect to Ray cluster
    if not ray.is_initialized():
        print(f"\n🔌 Connecting to Ray cluster at: {args.ray_address}")
        try:
            ray.init(address=args.ray_address, ignore_reinit_error=True)
        except Exception as e:
            print(f"❌ Failed to connect to Ray cluster: {e}")
            sys.exit(1)

    print(f"\n🧹 Dispatching cleanup tasks to {args.num_workers} workers...")

    # Dispatch cleanup tasks to all workers
    futures = [cleanup_ray_sessions_on_node.remote() for _ in range(args.num_workers)]

    try:
        results = ray.get(futures)
    except Exception as e:
        print(f"❌ Error getting results: {e}")
        sys.exit(1)

    # Analyze results
    print("\n" + "="*80)
    print("CLEANUP RESULTS")
    print("="*80)

    # Group results by hostname
    node_results = {}
    for result in results:
        hostname = result['hostname']
        if hostname not in node_results:
            node_results[hostname] = result

    success_count = 0
    total_sessions_cleaned = 0

    for hostname, result in sorted(node_results.items()):
        status = "✅" if result['success'] else "❌"
        print(f"\n{status} {hostname}")
        print(f"  {result['message']}")

        if result['sessions_found']:
            print(f"  Sessions found:")
            for session in result['sessions_found']:
                print(f"    - {session}")

        if result['success']:
            success_count += 1
            total_sessions_cleaned += len(result['sessions_found'])

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Nodes cleaned: {success_count}/{len(node_results)}")
    print(f"Total sessions cleaned: {total_sessions_cleaned}")

    if success_count == len(node_results):
        print("\n✅ All nodes cleaned successfully!")
        print("\n💡 Next steps:")
        print("   1. Restart Ray cluster: ray stop && ray start --head ...")
        print("   2. Or continue with existing cluster (sessions will be recreated)")
    else:
        print(f"\n⚠️  {len(node_results) - success_count} node(s) failed to clean up")
        sys.exit(1)


if __name__ == "__main__":
    main()
