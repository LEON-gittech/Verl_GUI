# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Docker container management utilities for Ray cluster."""

import os
import subprocess
import logging
from typing import List, Optional

import ray

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=1, resources={"docker_cleaner": 1})
def _cleanup_docker_containers_on_node() -> str:
    """
    Remote function to clean up Docker containers on a single node.
    Must be executed on nodes with docker_cleaner resource.
    """
    node_ip = os.getenv('RAY_NODE_IP_ADDRESS', 'unknown')

    try:
        # Step 1: Stop and remove all containers
        result = subprocess.run(['docker', 'ps', '-aq'], capture_output=True, text=True, check=False)
        all_containers = result.stdout.strip().split('\n') if result.stdout.strip() else []
        all_containers = [c for c in all_containers if c]

        if all_containers:
            containers_str = ' '.join(all_containers)
            subprocess.run(f'echo "{containers_str}" | xargs -r docker kill', shell=True, check=False,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(f'echo "{containers_str}" | xargs -r docker rm -f', shell=True, check=False,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Step 2: Prune resources silently
        subprocess.run(['docker', 'container', 'prune', '-f'], check=False,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['docker', 'network', 'prune', '-f'], check=False,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['docker', 'image', 'prune', '-f'], check=False,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Step 3: Verify cleanup
        remaining_result = subprocess.run(['docker', 'ps', '-aq'], capture_output=True, text=True, check=False)
        remaining_containers = remaining_result.stdout.strip().split('\n') if remaining_result.stdout.strip() else []
        remaining_containers = [c for c in remaining_containers if c]

        if remaining_containers:
            return f"Node {node_ip}: Cleanup completed (partial: {len(remaining_containers)} remaining)"
        else:
            return f"Node {node_ip}: Cleanup completed successfully"

    except FileNotFoundError:
        return f"Node {node_ip}: Docker not found, skipped"
    except Exception as e:
        return f"Node {node_ip}: Cleanup error: {e}"


class DockerManager:
    """Manages Docker container lifecycle across Ray cluster nodes."""
    
    @staticmethod
    def cleanup_all_containers(timeout: int = 60) -> List[str]:
        """
        Clean up Docker containers on all nodes with docker_cleaner resource.

        Args:
            timeout: Maximum time to wait for cleanup (seconds)

        Returns:
            List of cleanup result messages from each node
        """
        # Check for nodes with docker_cleaner resource
        all_resources = ray.cluster_resources().keys()
        docker_cleaner_resources = [r for r in all_resources if r == "docker_cleaner"]

        if not docker_cleaner_resources:
            logger.info("No docker_cleaner resources found, skipping cleanup")
            return ["No docker_cleaner resources found"]

        # Get count of nodes with docker_cleaner
        docker_cleaner_count = int(ray.cluster_resources().get("docker_cleaner", 0))
        logger.info(f"Cleaning Docker containers on {docker_cleaner_count} nodes...")

        # Launch cleanup tasks in parallel
        cleanup_futures = [_cleanup_docker_containers_on_node.remote() for _ in range(docker_cleaner_count)]

        # Wait for all cleanup tasks to complete
        try:
            cleanup_results = ray.get(cleanup_futures, timeout=timeout)

            # Count status
            successful = sum(1 for r in cleanup_results if "successfully" in r.lower())
            partial = sum(1 for r in cleanup_results if "partial" in r.lower())
            failed = sum(1 for r in cleanup_results if "error" in r.lower())

            # Single summary line
            logger.info(f"Docker cleanup completed: {successful} success, {partial} partial, {failed} failed")

            return cleanup_results
        except ray.exceptions.GetTimeoutError:
            logger.warning(f"Docker cleanup timed out after {timeout}s")
            return [f"Cleanup timed out after {timeout}s"]
        except Exception as e:
            logger.error(f"Docker cleanup error: {e}")
            return [f"Cleanup error: {e}"]
    
    @staticmethod
    def verify_docker_resources() -> bool:
        """
        Verify that Docker resources are available in the Ray cluster.

        Returns:
            True if docker_cleaner resources are found, False otherwise
        """
        docker_cleaner_count = int(ray.cluster_resources().get("docker_cleaner", 0))
        return docker_cleaner_count > 0