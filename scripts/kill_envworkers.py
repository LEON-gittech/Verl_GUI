#!/usr/bin/env python3
"""
Kill all EnvWorker actors in the Ray cluster.
This forces them to respawn and reload with the latest code.
"""

import ray
import sys
from omegaconf import OmegaConf

def kill_all_envworkers():
    """Kill all EnvWorker actors in the cluster."""

    # Parse command line arguments
    cli_args = OmegaConf.from_cli()
    ray_address = cli_args.pop("ray_address", "auto")

    print("\n" + "="*80)
    print("KILLING ALL ENVWORKER ACTORS")
    print("="*80 + "\n")

    # Connect to Ray cluster
    if not ray.is_initialized():
        print(f"Connecting to Ray cluster at: {ray_address}")
        ray.init(address=ray_address)

    # Get all actors in the cluster
    all_actors = ray.util.list_named_actors(all_namespaces=True)

    print(f"Found {len(all_actors)} total actors in cluster\n")

    # Filter EnvWorker actors
    envworker_actors = [actor for actor in all_actors if "EnvWorker" in actor['name']]

    if not envworker_actors:
        print("❌ No EnvWorker actors found!")
        return 0

    print(f"Found {len(envworker_actors)} EnvWorker actors:")
    for actor in envworker_actors:
        print(f"  - {actor['name']} (namespace: {actor['namespace']})")
    print()

    # Kill each EnvWorker
    killed_count = 0
    failed_count = 0

    for actor_info in envworker_actors:
        actor_name = actor_info['name']
        namespace = actor_info['namespace']

        try:
            # Get actor handle
            actor = ray.get_actor(actor_name, namespace=namespace)

            # Kill the actor
            ray.kill(actor)
            print(f"✓ Killed: {actor_name}")
            killed_count += 1

        except Exception as e:
            print(f"✗ Failed to kill {actor_name}: {e}")
            failed_count += 1

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\nKilled: {killed_count}/{len(envworker_actors)} EnvWorker actors")

    if failed_count > 0:
        print(f"Failed: {failed_count} actors")

    if killed_count == len(envworker_actors):
        print("\n✅ All EnvWorker actors killed successfully!")
        print("\nNext steps:")
        print("  1. EnvWorkers will automatically respawn when needed")
        print("  2. They will load the latest OSWorld code from Ray's working_dir")
        print("  3. New code will use OSWORLD_BASE_DIR with correct HuggingFace URLs")
    else:
        print(f"\n⚠️  Some actors failed to kill")

    print("\n" + "="*80 + "\n")

    return 0 if killed_count == len(envworker_actors) else 1


if __name__ == "__main__":
    sys.exit(kill_all_envworkers())
