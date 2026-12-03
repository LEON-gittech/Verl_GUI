#!/usr/bin/env python3
"""
Test script for Ray-based EnvWorker reset across multiple nodes.
This tests the Ray cluster started with scripts/start_ray_with_kvm.sh
to verify KVM access and proper resource distribution.
"""

import ray
import sys
import time
import traceback
import os
from pathlib import Path
from typing import Dict, List, Tuple

# Add project root and OSWorld to path
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "OSWorld"))

from verl.trainer.config import PPOConfig

# Simplified EnvWorker for testing - no PPOConfig dependency
@ray.remote
class SimplifiedEnvWorker:
    """Simplified Ray actor for testing - no PPOConfig dependency."""
    
    def __init__(self, worker_idx: int):
        """Initialize simplified environment worker.
        
        Args:
            worker_idx: Worker index for identification
        """
        import sys
        import os
        import logging
        import time
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format=f'[Worker {worker_idx}] %(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(f"EnvWorker_{worker_idx}")
        
        self.worker_idx = worker_idx
        self.max_steps = 15  # Hardcoded instead of from config
        self.cache_dir = f"cache_dirs/cache_{worker_idx % 8}"
        
        # Import OSWorld modules after Ray actor initialization
        self.logger.info(f"Worker {worker_idx} starting imports...")
        import_start = time.time()
        
        # Add OSWorld to path if needed
        osworld_path = os.environ.get(
            "OSWORLD_PATH",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "OSWorld"),
        )
        if osworld_path not in sys.path:
            sys.path.insert(0, osworld_path)
            self.logger.info(f"Added {osworld_path} to sys.path")
        
        from desktop_env.desktop_env import DesktopEnv
        self.DesktopEnv = DesktopEnv
        
        import_time = time.time() - import_start
        self.logger.info(f"Imports completed in {import_time:.2f}s")
        
        # Check working directory and KVM access
        self.logger.info(f"Working directory: {os.getcwd()}")
        self.logger.info(f"Python path: {sys.path[:3]}")
        
        # Check KVM access
        if os.path.exists('/dev/kvm'):
            kvm_stat = os.stat('/dev/kvm')
            self.logger.info(f"KVM device exists: mode={oct(kvm_stat.st_mode)}, "
                           f"uid={kvm_stat.st_uid}, gid={kvm_stat.st_gid}")
            
            # Try to open KVM to verify access
            try:
                with open('/dev/kvm', 'r') as f:
                    self.logger.info("✓ KVM device is accessible")
            except Exception as e:
                self.logger.error(f"✗ Cannot access KVM device: {e}")
        else:
            self.logger.error("✗ KVM device not found at /dev/kvm")
        
        self.env = None
        self.logger.info(f"Worker {worker_idx} initialized successfully")
    
    def reset(self, task_config: Dict) -> Dict:
        """Reset environment with a specific task configuration.
        
        Args:
            task_config: Task configuration dictionary
            
        Returns:
            Dictionary with reset results
        """
        import time
        
        self.logger.info(f"Starting reset with task {task_config.get('id', 'unknown')[:8]}...")
        reset_start = time.time()
        
        try:
            # Create new environment with hardcoded settings
            self.logger.info("Creating DesktopEnv instance...")
            self.env = self.DesktopEnv(
                action_space="pyautogui",
                headless=True,
                os_type="Ubuntu",
                provider_name="docker",
                require_a11y_tree=False,
                enable_recording=False,
                cache_dir=self.cache_dir
            )
            
            # Reset with task config
            self.logger.info("Calling env.reset()...")
            obs_messages = self.env.reset(task_config=task_config)
            
            # Check if files were downloaded successfully
            downloaded_files = self.check_downloaded_files(task_config)
            
            reset_time = time.time() - reset_start
            self.logger.info(f"Reset completed in {reset_time:.2f}s")
            
            return {
                'success': True,
                'obs_messages': obs_messages,
                'reset_time': reset_time,
                'worker_idx': self.worker_idx,
                'downloaded_files': downloaded_files
            }
            
        except Exception as e:
            reset_time = time.time() - reset_start
            self.logger.error(f"Reset failed after {reset_time:.2f}s: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            
            # Try to check files even on failure
            downloaded_files = self.check_downloaded_files(task_config) if task_config else {}
            
            return {
                'success': False,
                'error': str(e),
                'reset_time': reset_time,
                'worker_idx': self.worker_idx,
                'obs_messages': None,
                'downloaded_files': downloaded_files
            }
    
    def check_downloaded_files(self, task_config: Dict) -> Dict:
        """Check if files specified in task config were downloaded.
        
        Uses the same logic as the evaluator's get_vm_file function.
        
        Args:
            task_config: Task configuration dictionary
            
        Returns:
            Dictionary with file check results
        """
        file_results = {}
        
        # Check if we have the environment controller to check files in the VM
        if not self.env or not hasattr(self.env, 'controller'):
            self.logger.warning(f"Worker {self.worker_idx}: No controller available to check files")
            return file_results
        
        # Extract file paths from config - same as evaluator
        for config_item in task_config.get('config', []):
            if config_item.get('type') == 'download':
                files = config_item.get('parameters', {}).get('files', [])
                for file_info in files:
                    file_path = file_info.get('path', '')
                    url = file_info.get('url', '')[:50] + '...' if len(file_info.get('url', '')) > 50 else file_info.get('url', '')
                    
                    if file_path:
                        # Use the same logic as evaluator's get_vm_file
                        try:
                            # Try to get file from VM using controller.get_file()
                            file_content = self.env.controller.get_file(file_path)
                            
                            if file_content is not None:
                                # File exists in VM, get its size
                                file_size = len(file_content)
                                self.logger.info(f"✓ Worker {self.worker_idx}: File found in VM: {file_path} ({file_size} bytes)")
                                file_results[file_path] = {
                                    'exists': True,
                                    'size': file_size,
                                    'url': url
                                }
                            else:
                                # File not found in VM
                                self.logger.warning(f"✗ Worker {self.worker_idx}: File NOT found in VM: {file_path}")
                                self.logger.warning(f"  URL: {url}")
                                file_results[file_path] = {
                                    'exists': False,
                                    'error': 'get_file returned None',
                                    'url': url
                                }
                                
                        except Exception as e:
                            # Error getting file from VM
                            self.logger.error(f"✗ Worker {self.worker_idx}: Exception checking file: {e}")
                            file_results[file_path] = {
                                'exists': False,
                                'error': str(e),
                                'url': url
                            }
        
        return file_results
    
    def get_worker_info(self) -> Dict:
        """Get worker information for debugging."""
        import os
        return {
            'worker_idx': self.worker_idx,
            'worker_type': 'simplified',
            'pid': os.getpid(),
            'cache_dir': self.cache_dir,
            'env_created': self.env is not None
        }
    
    def cleanup(self):
        """Clean up environment resources."""
        if self.env:
            try:
                self.env.close()
                self.logger.info("Environment closed successfully")
            except Exception as e:
                self.logger.error(f"Error closing environment: {e}")

# Test task configurations - actual task configs from OSWorld evaluation examples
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
                            # Reverted to local file server URL:
                            "url": "http://127.0.0.1:5000/get/357ef137-7eeb-4c80-a3bb-0951f26a8aff.json/Multiply_Time_Number.xlsx",
                            # Google Drive URL (commented out):
                            # "url": "https://drive.usercontent.google.com/download?id=1sOEf4lBmj7CrZytbPfqUhDGnIqhAa6WL&export=download&authuser=0&confirm=t&uuid=65393df5-96b7-45e9-bdd8-be51c1794e72&at=APZUnTUTe0CZiQEw-iZSZOA4Hcrl:1706016332794",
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
                            # Reverted to local file server URL:
                            "url": "http://127.0.0.1:5000/get/b148e375-fe0b-4bec-90e7-38632b0d73c2.json/white_background.xcf",
                            # Google Drive URL (commented out):
                            # "url": "https://drive.google.com/uc?export=download&id=1CqcNw_8O0VeLuD0VkVTgDHOoUMFQNOXN",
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
                            # Reverted to local file server URL:
                            "url": "http://127.0.0.1:5000/get/77b8ab4d-994f-43ac-8930-8ca087d7c4b4.json/The_Lost_River_Of_Dreams.jpg",
                            # Google Drive URL (commented out):
                            # "url": "https://drive.usercontent.google.com/download?id=13ECFsPxznuoCANto21ijj9OzP0APukIH&export=download&authuser=0&confirm=t&uuid=d8f2dd03-8992-4646-be62-3a3cf89583f2&at=APZUnTVsR0xmbXvpFIpXLzCcLrMa:1705062951627",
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

# For backward compatibility
TEST_TASK = TEST_TASKS[0]

def create_test_config():
    """Create a minimal PPOConfig for testing."""
    config = PPOConfig()
    config.env.num_envs = 24  # Full production scale
    config.env.max_steps = 15
    
    # Set model path to avoid tokenizer download error
    config.worker.actor.model.model_path = "ByteDance-Seed/UI-TARS-1.5-7B"
    config.worker.actor.model.trust_remote_code = True
    
    # Set other required configs
    config.data.max_prompt_length = 65536
    
    return config

def verify_kvm_access():
    """Verify that Ray actors can access KVM."""
    print("\n" + "="*60)
    print("Verifying KVM Access in Ray Cluster")
    print("="*60)
    
    @ray.remote
    class KVMChecker:
        def check_kvm(self):
            import os
            import sys
            results = {
                'pid': os.getpid(),
                'cwd': os.getcwd(),  # Check current working directory
                'python_path': sys.path[:5],  # First 5 paths
                'kvm_exists': os.path.exists('/dev/kvm'),
                'kvm_accessible': False,
                'cgroup_info': '',
                'in_ray_cgroup': False
            }
            
            # Check KVM accessibility
            if results['kvm_exists']:
                try:
                    with open('/dev/kvm', 'r') as f:
                        pass
                    results['kvm_accessible'] = True
                except:
                    pass
            
            # Check cgroup
            try:
                with open(f"/proc/{os.getpid()}/cgroup", 'r') as f:
                    cgroup_info = f.read()
                    results['cgroup_info'] = cgroup_info[:200]
                    results['in_ray_cgroup'] = 'ray' in cgroup_info.lower()
            except:
                pass
            
            return results
    
    # Test on each node
    resources = ray.cluster_resources()
    docker_nodes = sorted([r for r in resources.keys() if "docker:" in r and "cleaner" not in r])
    
    print(f"Testing KVM access on {len(docker_nodes)} nodes...")
    kvm_results = {}
    
    for node_resource in docker_nodes:
        node_ip = node_resource.split(':')[1] if ':' in node_resource else 'unknown'
        
        # Create actor on specific node WITHOUT runtime_env
        # PYTHONPATH should be set globally before starting Ray
        checker = KVMChecker.options(
            resources={node_resource: 0.1}
        ).remote()
        result = ray.get(checker.check_kvm.remote())
        kvm_results[node_ip] = result
        
        print(f"\nNode {node_ip}:")
        print(f"  Working Dir: {result.get('cwd', 'unknown')}")
        print(f"  Python Path: {result.get('python_path', [])}")
        print(f"  KVM exists: {result['kvm_exists']}")
        print(f"  KVM accessible: {result['kvm_accessible']}")
        print(f"  In Ray cgroup: {result['in_ray_cgroup']}")
        
        if result['kvm_accessible']:
            print(f"  ✓ KVM access OK")
        else:
            print(f"  ✗ KVM access FAILED")
        
        ray.kill(checker)
    
    # Summary
    accessible_count = sum(1 for r in kvm_results.values() if r['kvm_accessible'])
    print(f"\nKVM Access Summary: {accessible_count}/{len(kvm_results)} nodes have KVM access")
    
    return accessible_count == len(kvm_results)

def test_cross_node_reset(num_workers: int = 24):
    """Test EnvWorkers resetting across all nodes in the cluster."""
    print("\n" + "="*60)
    print(f"Testing Cross-Node Reset with {num_workers} Workers")
    print("="*60)
    
    config = create_test_config()
    config.env.num_envs = num_workers
    
    # Get Docker resources from cluster
    resources = ray.cluster_resources()
    docker_resources = sorted([r for r in resources.keys() if "docker:" in r and "cleaner" not in r])
    
    if not docker_resources:
        print("✗ No Docker resources found in cluster!")
        print("  Make sure Ray was started with scripts/start_ray_with_kvm.sh")
        return 0, num_workers
    
    print(f"Found {len(docker_resources)} Docker nodes in cluster:")
    for resource in docker_resources:
        node_ip = resource.split(':')[1] if ':' in resource else resource
        slots = resources[resource]
        print(f"  {node_ip}: {slots} slots")
    
    # Calculate worker distribution
    total_slots = sum(resources[r] for r in docker_resources)
    workers_per_node = num_workers // len(docker_resources)
    extra_workers = num_workers % len(docker_resources)
    
    print(f"\nDistributing {num_workers} workers across {len(docker_resources)} nodes")
    print(f"  Base: {workers_per_node} workers per node")
    if extra_workers:
        print(f"  Extra: {extra_workers} additional workers on first nodes")
    
    # Create workers with explicit node distribution - STAGGERED
    workers = []
    worker_node_mapping = {}
    worker_idx = 0
    
    print("\n" + "="*40)
    print("STAGGERED ACTOR CREATION")
    print("Creating actors one by one with verification")
    print("="*40)
    
    for node_idx, docker_resource in enumerate(docker_resources):
        node_ip = docker_resource.split(':')[1] if ':' in docker_resource else 'unknown'
        
        # Calculate workers for this node
        node_workers = workers_per_node
        if node_idx < extra_workers:
            node_workers += 1
        
        print(f"\nCreating {node_workers} workers on node {node_ip}...")
        
        for _ in range(node_workers):
            # Create simplified worker WITHOUT PPOConfig
            worker = SimplifiedEnvWorker.options(
                resources={docker_resource: 1},
                name=f"env_worker_{worker_idx}_on_{node_ip}"
            ).remote(
                worker_idx=worker_idx
            )
            
            # Verify worker is initialized before creating next one
            try:
                info = ray.get(worker.get_worker_info.remote(), timeout=10)
                print(f"  ✓ Worker {worker_idx} initialized: {info.get('worker_type', 'unknown')}")
                workers.append(worker)
                worker_node_mapping[worker_idx] = node_ip
            except Exception as e:
                print(f"  ✗ Worker {worker_idx} initialization failed/timeout: {e}")
                # Still add it to try later
                workers.append(worker)
                worker_node_mapping[worker_idx] = node_ip
            
            worker_idx += 1
            
            # Small delay between workers to avoid bottleneck
            if worker_idx < num_workers:
                time.sleep(0.5)  # 500ms delay between actors
    
    # Show distribution summary
    print("\n" + "-"*40)
    print("Worker Distribution Summary:")
    node_counts = {}
    for wid, node in worker_node_mapping.items():
        node_counts[node] = node_counts.get(node, 0) + 1
    for node, count in sorted(node_counts.items()):
        print(f"  Node {node}: {count} workers")
    print("-"*40)
    
    # Test reset in parallel
    print(f"\nStarting parallel reset of {num_workers} workers...")
    start_time = time.time()
    
    # Submit all reset tasks
    reset_futures = [
        worker.reset.remote(TEST_TASK)
        for worker in workers
    ]
    
    # Track results by node
    node_results = {node: {'success': 0, 'failed': 0} for node in node_counts.keys()}
    success_count = 0
    failed_count = 0
    
    # Wait for results with progress updates
    for i, future in enumerate(reset_futures):
        node_ip = worker_node_mapping[i]
        
        try:
            result = ray.get(future, timeout=300)
            elapsed = time.time() - start_time
            
            if result.get('obs_messages') is not None:
                # Check file downloads
                downloaded = result.get('downloaded_files', {})
                files_ok = all(f.get('exists', False) for f in downloaded.values()) if downloaded else True
                file_status = "✓ Files OK" if files_ok else "✗ Files missing"
                
                print(f"✓ Worker {i} (node {node_ip}) reset successful at {elapsed:.2f}s - {file_status}")
                success_count += 1
                node_results[node_ip]['success'] += 1
            else:
                # Check file downloads even on failure
                downloaded = result.get('downloaded_files', {})
                files_ok = all(f.get('exists', False) for f in downloaded.values()) if downloaded else False
                file_status = "✓ Files OK" if files_ok else "✗ Files missing"
                
                print(f"✗ Worker {i} (node {node_ip}) reset failed at {elapsed:.2f}s - {file_status}")
                failed_count += 1
                node_results[node_ip]['failed'] += 1
                
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"✗ Worker {i} (node {node_ip}) exception at {elapsed:.2f}s: {e}")
            failed_count += 1
            node_results[node_ip]['failed'] += 1
    
    total_elapsed = time.time() - start_time
    
    # Results summary
    print("\n" + "="*60)
    print(f"Results after {total_elapsed:.2f}s")
    print("="*60)
    
    # Per-node results
    print("\nPer-Node Results:")
    for node in sorted(node_results.keys()):
        s = node_results[node]['success']
        f = node_results[node]['failed']
        total = s + f
        rate = (s / total * 100) if total > 0 else 0
        print(f"  Node {node}: {s}/{total} success ({rate:.1f}%)")
    
    # Overall results
    print(f"\nOverall Results:")
    print(f"  Success: {success_count}/{num_workers} ({success_count/num_workers*100:.1f}%)")
    print(f"  Failed:  {failed_count}/{num_workers} ({failed_count/num_workers*100:.1f}%)")
    
    # Performance analysis
    if success_count > 0:
        print(f"\nPerformance:")
        print(f"  Average time per worker: {total_elapsed/num_workers:.2f}s")
        print(f"  Total time: {total_elapsed:.2f}s")
    
    # Cleanup
    for worker in workers:
        ray.kill(worker)
    
    return success_count, failed_count

def test_incremental_load():
    """Test with increasing number of workers to find breaking point."""
    print("\n" + "="*60)
    print("Testing Incremental Load")
    print("="*60)
    
    test_sizes = [1, 4, 8, 12, 16, 20, 24]
    results = []
    
    for size in test_sizes:
        print(f"\n>>> Testing with {size} workers...")
        success, failed = test_cross_node_reset(size)
        rate = (success / size * 100) if size > 0 else 0
        results.append((size, success, failed, rate))
        
        # Stop if success rate drops below 50%
        if rate < 50:
            print(f"\nStopping test - success rate dropped to {rate:.1f}%")
            break
    
    # Summary
    print("\n" + "="*60)
    print("Incremental Load Test Summary")
    print("="*60)
    for size, success, failed, rate in results:
        print(f"  {size:2d} workers: {success:2d} success, {failed:2d} failed ({rate:.1f}%)")
    
    return results

def test_rollout_scenario():
    """Test with exact rollout scenario - 24 workers with same task ID, 3 different tasks."""
    print("\n" + "="*60)
    print("Testing Rollout Scenario (24 workers, same task, 3 rounds)")
    print("="*60)
    
    config = create_test_config()
    config.env.num_envs = 24
    
    # Get Docker resources from cluster
    resources = ray.cluster_resources()
    docker_resources = sorted([r for r in resources.keys() if "docker:" in r and "cleaner" not in r])
    
    if not docker_resources:
        print("✗ No Docker resources found in cluster!")
        return []
    
    print(f"Found {len(docker_resources)} Docker nodes")
    
    results_by_task = []
    
    # Test each task ID with all 24 workers (simulating rollout rounds)
    for round_idx, test_task in enumerate(TEST_TASKS):
        print(f"\n" + "-"*60)
        print(f"Round {round_idx + 1}/3: Testing task {test_task['id'][:8]}...")
        print(f"All 24 workers will reset with the SAME task ID")
        print("-"*60)
        
        # Create 24 workers distributed across nodes
        workers = []
        worker_node_mapping = {}
        
        for i in range(24):
            docker_resource = docker_resources[i % len(docker_resources)]
            node_ip = docker_resource.split(':')[1] if ':' in docker_resource else 'unknown'
            
            # Create simplified worker WITHOUT PPOConfig
            worker = SimplifiedEnvWorker.options(
                resources={docker_resource: 1},
                name=f"env_worker_{i}_round_{round_idx}"
            ).remote(
                worker_idx=i
            )
            workers.append(worker)
            worker_node_mapping[i] = node_ip
        
        print(f"Created 24 workers across {len(docker_resources)} nodes")
        
        # Reset all 24 workers WITH THE SAME TASK
        start_time = time.time()
        print(f"Resetting all 24 workers with task {test_task['id'][:8]}...")
        
        reset_futures = [
            worker.reset.remote(test_task)  # Same task for all workers
            for worker in workers
        ]
        
        # Wait for results
        success_count = 0
        failed_count = 0
        node_results = {}
        file_download_stats = {'success': 0, 'failed': 0, 'details': []}
        
        for i, future in enumerate(reset_futures):
            node_ip = worker_node_mapping[i]
            if node_ip not in node_results:
                node_results[node_ip] = {'success': 0, 'failed': 0}
            
            try:
                result = ray.get(future, timeout=300)
                if result.get('obs_messages') is not None:
                    # Check file downloads
                    downloaded = result.get('downloaded_files', {})
                    files_ok = all(f.get('exists', False) for f in downloaded.values()) if downloaded else True
                    
                    # Collect detailed file info
                    for path, info in downloaded.items():
                        file_download_stats['details'].append({
                            'worker': i,
                            'file': path,
                            'exists': info.get('exists', False),
                            'size': info.get('size', 0),
                            'error': info.get('error', '')
                        })
                    
                    file_status = "✓ Files" if files_ok else "✗ Missing files"
                    
                    if files_ok:
                        file_download_stats['success'] += 1
                    else:
                        file_download_stats['failed'] += 1
                    
                    success_count += 1
                    node_results[node_ip]['success'] += 1
                    print(f"✓ Worker {i} success - {file_status}")
                else:
                    # Check file downloads even on failure
                    downloaded = result.get('downloaded_files', {})
                    files_ok = all(f.get('exists', False) for f in downloaded.values()) if downloaded else False
                    
                    # Collect detailed file info
                    for path, info in downloaded.items():
                        file_download_stats['details'].append({
                            'worker': i,
                            'file': path,
                            'exists': info.get('exists', False),
                            'size': info.get('size', 0),
                            'error': info.get('error', '')
                        })
                    
                    file_status = "✓ Files" if files_ok else "✗ Missing files"
                    
                    if files_ok:
                        file_download_stats['success'] += 1
                    else:
                        file_download_stats['failed'] += 1
                    
                    failed_count += 1
                    node_results[node_ip]['failed'] += 1
                    print(f"✗ Worker {i} failed - {file_status}")
            except Exception as e:
                print(f"✗ Worker {i} exception: {str(e)[:100]}")
                failed_count += 1
                node_results[node_ip]['failed'] += 1
                file_download_stats['failed'] += 1
        
        elapsed = time.time() - start_time
        
        # Print round results
        print(f"\nRound {round_idx + 1} Results (Task {test_task['id'][:8]}):")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Success: {success_count}/24 ({success_count/24*100:.1f}%)")
        print(f"  Failed: {failed_count}/24")
        print(f"  File Downloads: {file_download_stats['success']} workers OK, {file_download_stats['failed']} workers failed")
        
        # Detailed file download analysis
        if file_download_stats['details']:
            failed_downloads = [d for d in file_download_stats['details'] if not d['exists']]
            if failed_downloads:
                print("\n  ⚠️ Failed File Downloads:")
                for detail in failed_downloads[:5]:  # Show first 5 failures
                    print(f"    Worker {detail['worker']}: {detail['file']}")
                    if detail['error']:
                        print(f"      Error: {detail['error']}")
                if len(failed_downloads) > 5:
                    print(f"    ... and {len(failed_downloads) - 5} more failures")
        
        results_by_task.append({
            'task_id': test_task['id'],
            'round': round_idx + 1,
            'success': success_count,
            'failed': failed_count,
            'time': elapsed,
            'file_downloads': {
                'success': file_download_stats['success'],
                'failed': file_download_stats['failed']
            }
        })
        
        # Cleanup workers
        for worker in workers:
            ray.kill(worker)
    
    # Summary
    print("\n" + "="*60)
    print("ROLLOUT SCENARIO SUMMARY")
    print("="*60)
    
    total_time = sum(r['time'] for r in results_by_task)
    total_success = sum(r['success'] for r in results_by_task)
    total_workers = len(results_by_task) * 24
    total_file_success = sum(r['file_downloads']['success'] for r in results_by_task)
    total_file_failed = sum(r['file_downloads']['failed'] for r in results_by_task)
    
    for result in results_by_task:
        file_stats = f"Files: {result['file_downloads']['success']}✓/{result['file_downloads']['failed']}✗"
        print(f"Round {result['round']}: {result['success']}/24 success in {result['time']:.2f}s - {file_stats}")
    
    print(f"\nTotal: {total_success}/{total_workers} ({total_success/total_workers*100:.1f}%) in {total_time:.2f}s")
    print(f"File Downloads: {total_file_success} succeeded, {total_file_failed} failed")
    
    # Diagnose the issue
    if total_file_failed > total_workers * 0.1:  # More than 10% file download failures
        print(f"\n⚠️  HIGH FILE DOWNLOAD FAILURE RATE: {total_file_failed/total_workers*100:.1f}%")
        print("   This indicates network issues or Google Drive rate limiting")
        print("   Consider:")
        print("   - Using a CDN or cloud storage with higher rate limits")
        print("   - Implementing retry logic for file downloads")
        print("   - Pre-caching files on worker nodes")
    
    if total_time > 180:  # More than 3 minutes
        print(f"\n⚠️  WARNING: Total time {total_time:.2f}s exceeds 3 minutes!")
        print("   This matches the rollout cluster slowness issue")
    
    return results_by_task

def main():
    """Main test function."""
    print("Ray Cluster KVM Test")
    print("=" * 60)
    print("This test verifies the Ray cluster started with scripts/start_ray_with_kvm.sh")
    print(f"Ray version: {ray.__version__}")
    
    # Connect to existing cluster
    try:
        # Since we're on the head node, just use ray.init() without address
        ray.init(ignore_reinit_error=True)
        print("✓ Connected to existing Ray cluster")
        
        # Check Ray's object store memory size
        import psutil
        try:
            # Get Ray's internal state about object store
            from ray._private.internal_api import memory_summary
            print("\n" + "="*60)
            print("RAY MEMORY AND OBJECT STORE INFO")
            print("="*60)
            
            # Print memory summary
            mem_summary = memory_summary()
            if mem_summary:
                print("Memory Summary (first 1000 chars):")
                print(mem_summary[:1000])
            
            # Get system memory info
            mem = psutil.virtual_memory()
            print(f"\nSystem Memory:")
            print(f"  Total: {mem.total / (1024**3):.2f} GB")
            print(f"  Available: {mem.available / (1024**3):.2f} GB")
            print(f"  Used: {mem.percent:.1f}%")
            
            # Try to get object store stats
            try:
                from ray._private.internal_api import get_store_stats
                stats = get_store_stats()
                print(f"\nObject Store Stats:")
                print(f"  {stats}")
            except:
                pass
                
            print("="*60)
        except Exception as e:
            print(f"Could not get detailed memory info: {e}")
    except Exception as e:
        print(f"✗ Failed to connect to Ray cluster: {e}")
        print("  Trying with explicit address...")
        try:
            ray.init(address="ray://127.0.0.1:2468", ignore_reinit_error=True)
            print("✓ Connected to Ray cluster at port 2468")
        except Exception as e2:
            print(f"✗ Still failed: {e2}")
            print("  Make sure Ray is running with: bash scripts/start_ray_with_kvm.sh")
            sys.exit(1)
    
    # Print cluster resources
    print("\nCluster Resources:")
    resources = ray.cluster_resources()
    
    # Count nodes and resources
    docker_nodes = sorted([r for r in resources.keys() if "docker:" in r and "cleaner" not in r])
    docker_cleaners = resources.get("docker_cleaner", 0)
    
    print(f"  Total CPUs: {resources.get('CPU', 0)}")
    print(f"  Total Memory: {resources.get('memory', 0) / (1024**3):.2f} GB")
    print(f"  Docker Nodes: {len(docker_nodes)}")
    print(f"  Docker Cleaners: {docker_cleaners}")
    
    for node in docker_nodes:
        print(f"    {node}: {resources[node]} slots")
    
    try:
        # Test 1: Verify KVM access
        print("\n[Test 1: KVM Access Verification]")
        kvm_ok = verify_kvm_access()
        
        # Test 2: Rollout scenario - this is the key test!
        print("\n[Test 2: Rollout Scenario (24 workers, same task, 3 rounds)]")
        print("This simulates the exact rollout cluster behavior")
        rollout_results = test_rollout_scenario()
        
        # Optional: Run other tests if rollout scenario passes quickly
        if rollout_results and all(r['time'] < 60 for r in rollout_results):
            print("\n[Test 3: Small Scale (4 workers)]")
            s4, f4 = test_cross_node_reset(4)
            
            print("\n[Test 4: Full Scale (24 workers)]")
            s24, f24 = test_cross_node_reset(24)
        else:
            s4, f4 = 0, 0
            s24, f24 = 0, 0
        
        # Final Summary
        print("\n" + "="*60)
        print("FINAL SUMMARY")
        print("="*60)
        print(f"KVM Access: {'✓ PASS' if kvm_ok else '✗ FAIL'}")
        
        if rollout_results:
            print("\nRollout Scenario Results:")
            for r in rollout_results:
                print(f"  Round {r['round']}: {r['success']}/24 in {r['time']:.1f}s")
            total_time = sum(r['time'] for r in rollout_results)
            print(f"  Total time: {total_time:.1f}s")
            
            if total_time > 180:
                print(f"\n⚠️  PERFORMANCE ISSUE DETECTED!")
                print(f"  Rollout scenario took {total_time:.1f}s (> 3 minutes)")
                print("  This explains why the rollout cluster is slow")
        
        if s4 > 0 or s24 > 0:
            print(f"\nOther Tests:")
            print(f"  4 workers:  {s4}/4 success")
            print(f"  24 workers: {s24}/24 success")
        
        # Diagnosis
        if s24 < 20:  # Less than ~83% success
            print("\n⚠️  Low success rate detected!")
            print("Possible issues:")
            if not kvm_ok:
                print("  - KVM access is not working (cgroup fix may have failed)")
            print("  - Ray resource over-subscription")
            print("  - Docker container startup race conditions")
            print("  - Network/storage bottlenecks")
        else:
            print("\n✓ Cluster is working well with KVM fixes!")
        
        print("="*60)
        
    except KeyboardInterrupt:
        print("\nTest interrupted by user")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        traceback.print_exc()
    finally:
        ray.shutdown()

if __name__ == "__main__":
    main()