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

import logging
import time
from typing import List

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - GPUMemoryManager - %(message)s")


class GPUMemoryManager:
    """
    Manages GPU memory monitoring and parameter loading/offloading coordination.
    Runs only on the entry node and coordinates all workers via Ray.
    """
    
    def __init__(
        self,
        trainer_actor,
        poll_interval: float = 5.0,
        memory_threshold: float = 10.0,
        timeout: float = 300.0
    ):
        """
        Initialize GPU Memory Manager.
        
        Args:
            trainer_actor: The trainer actor containing worker groups
            poll_interval: Seconds between GPU memory checks
            memory_threshold: GPU utilization threshold (percent)
            timeout: Maximum time to wait for GPU availability (seconds)
        """
        self.trainer_actor = trainer_actor
        self.poll_interval = poll_interval
        self.memory_threshold = memory_threshold
        self.timeout = timeout
        
        # Track current state
        # Parameters are initially on GPU after model initialization
        self.params_on_gpu = True
        
    def get_gpu_utilization(self) -> List[float]:
        """
        Get GPU memory usage ratio for all GPUs on the entry node.
        Uses pynvml for accurate nvidia-smi equivalent information.
        
        Returns:
            List of GPU memory usage percentages (0-100)
        """
        if not torch.cuda.is_available():
            return []
            
        utilizations = []
        
        # Try using pynvml first (most accurate - matches nvidia-smi)
        try:
            import pynvml
            pynvml.nvmlInit()
            
            device_count = pynvml.nvmlDeviceGetCount()
            for i in range(device_count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    
                    # Calculate usage percentage from nvidia driver directly
                    usage_ratio = (mem_info.used / mem_info.total) * 100
                    utilizations.append(usage_ratio)
                    
                    # Log detailed memory info for debugging
                    logging.debug(f"GPU {i} (pynvml): used={mem_info.used/1024**3:.2f}GB, "
                                f"total={mem_info.total/1024**3:.2f}GB, "
                                f"usage={usage_ratio:.1f}%")
                    
                except Exception as e:
                    logging.warning(f"Failed to get GPU {i} info via pynvml: {e}")
                    utilizations.append(100.0)  # Assume busy if can't check
                    
        except ImportError:
            # Fallback to PyTorch methods if pynvml not available
            logging.warning("pynvml not available, falling back to PyTorch memory functions")
            for i in range(torch.cuda.device_count()):
                try:
                    # Get current memory stats from PyTorch
                    memory_allocated = torch.cuda.memory_allocated(i)
                    memory_reserved = torch.cuda.memory_reserved(i) 
                    memory_total = torch.cuda.get_device_properties(i).total_memory
                    
                    # Use the maximum of allocated and reserved for most accurate usage
                    memory_used = max(memory_allocated, memory_reserved)
                    
                    # Calculate memory usage percentage
                    if memory_total > 0:
                        usage_ratio = (memory_used / memory_total) * 100
                    else:
                        usage_ratio = 0.0
                        
                    utilizations.append(usage_ratio)
                    
                    # Log detailed memory info for debugging
                    logging.debug(f"GPU {i} (pytorch): allocated={memory_allocated/1024**3:.2f}GB, "
                                f"reserved={memory_reserved/1024**3:.2f}GB, "
                                f"total={memory_total/1024**3:.2f}GB, "
                                f"usage={usage_ratio:.1f}%")
                    
                except Exception as e:
                    logging.warning(f"Failed to get GPU {i} memory usage via PyTorch: {e}")
                    utilizations.append(100.0)  # Assume busy if can't check
        except Exception as e:
            logging.error(f"Failed to initialize GPU monitoring: {e}")
            # Return conservative estimate - assume all GPUs are busy
            for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
                utilizations.append(100.0)
                
        return utilizations
    
    def wait_for_gpu_availability(self) -> bool:
        """
        Wait for ALL GPUs' memory usage to drop below threshold.
        
        Returns:
            True if ALL GPUs' memory usage < threshold, False if timeout
        """
        start_time = time.time()
        check_count = 0
        # Log approximately every 30 seconds (or at least every check if poll_interval is long)
        log_interval = max(1, int(30.0 / self.poll_interval))
        last_above_threshold = []
        
        while time.time() - start_time < self.timeout:
            utilizations = self.get_gpu_utilization()
            
            if not utilizations:
                logging.warning("No GPUs detected on entry node")
                return False
            
            # Check if ALL GPUs are below threshold
            if all(u < self.memory_threshold for u in utilizations):
                # Always log success
                utilization_str = ", ".join(f"GPU{i}: {u:.1f}%" for i, u in enumerate(utilizations))
                logging.info(f"✓ ALL {len(utilizations)} GPUs are now below {self.memory_threshold}% threshold")
                logging.info(f"Final GPU memory usage: {utilization_str}")
                return True
            
            # Track which GPUs are above threshold
            above_threshold = [i for i, u in enumerate(utilizations) if u >= self.memory_threshold]
            
            # Log on first check, every N checks, or when the set of busy GPUs changes
            if check_count == 0 or check_count % log_interval == 0 or above_threshold != last_above_threshold:
                utilization_str = ", ".join(f"GPU{i}: {u:.1f}%" for i, u in enumerate(utilizations))
                above_str = ", ".join(f"GPU{i}" for i in above_threshold)
                logging.info(f"Waiting for GPU memory... {above_str} still above {self.memory_threshold}% "
                           f"[{utilization_str}]")
                last_above_threshold = above_threshold
            
            check_count += 1
            time.sleep(self.poll_interval)
        
        # Log final state on timeout
        utilization_str = ", ".join(f"GPU{i}: {u:.1f}%" for i, u in enumerate(utilizations))
        logging.warning(f"Timeout after {self.timeout}s. Final state: {utilization_str}")
        return False
    
    def load_parameters_to_gpu(self):
        """Load model parameters from CPU to GPU on all workers."""
        # Always attempt to load parameters to GPU to ensure consistency
        # This is safer than relying on state tracking which can get out of sync
        try:
            logging.info("Loading parameters to GPU on all workers...")
            
            # Load actor_rollout parameters
            if hasattr(self.trainer_actor, 'actor_rollout_wg'):
                self.trainer_actor.actor_rollout_wg.load_parameters_to_gpu()
                logging.info("Loaded actor_rollout parameters to GPU")
            
            # Load critic parameters if exists
            if hasattr(self.trainer_actor, 'critic_wg') and self.trainer_actor.use_critic:
                self.trainer_actor.critic_wg.load_parameters_to_gpu()
                logging.info("Loaded critic parameters to GPU")
            
            # Load ref_policy parameters if exists
            if hasattr(self.trainer_actor, 'ref_policy_wg') and self.trainer_actor.use_reference_policy:
                self.trainer_actor.ref_policy_wg.load_parameters_to_gpu()
                logging.info("Loaded ref_policy parameters to GPU")
            
            self.params_on_gpu = True
            logging.info("Successfully loaded all parameters to GPU")
            
        except Exception as e:
            logging.error(f"Failed to load parameters to GPU: {e}")
            raise
    
    def offload_parameters_to_cpu(self):
        """Offload model parameters from GPU to CPU on all workers."""
        if not self.params_on_gpu:
            logging.info("Parameters already on CPU, skipping offload")
            return
            
        try:
            logging.info("Offloading parameters to CPU on all workers...")
            
            # Offload actor_rollout parameters
            if hasattr(self.trainer_actor, 'actor_rollout_wg'):
                self.trainer_actor.actor_rollout_wg.offload_parameters_to_cpu()
                logging.info("Offloaded actor_rollout parameters to CPU")
            
            # Offload critic parameters if exists
            if hasattr(self.trainer_actor, 'critic_wg') and self.trainer_actor.use_critic:
                self.trainer_actor.critic_wg.offload_parameters_to_cpu()
                logging.info("Offloaded critic parameters to CPU")
            
            # Offload ref_policy parameters if exists
            if hasattr(self.trainer_actor, 'ref_policy_wg') and self.trainer_actor.use_reference_policy:
                self.trainer_actor.ref_policy_wg.offload_parameters_to_cpu()
                logging.info("Offloaded ref_policy parameters to CPU")
            
            self.params_on_gpu = False
            logging.info("Successfully offloaded all parameters to CPU")
            
        except Exception as e:
            logging.error(f"Failed to offload parameters to CPU: {e}")
            raise
    
    def manage_memory_for_response(self):
        """
        Main entry point for managing GPU memory when response.pt is detected.
        This runs in a separate thread on the entry node.
        
        Step-by-step process:
        1. Wait for ALL GPUs' memory usage to drop below threshold
        2. Only after GPU memory is available, load parameters back to GPU
        3. Resume training with parameters on GPU
        """
        try:
            # Step 1: Wait for ALL GPUs' memory to drop below threshold
            logging.info(f"Response.pt detected! Waiting for ALL GPUs' memory usage to drop below {self.memory_threshold}%...")
            if not self.wait_for_gpu_availability():
                logging.error(f"Timeout: GPU memory did not drop below {self.memory_threshold}% within {self.timeout}s")
                logging.error("Proceeding without GPU parameter loading - training may fail!")
                return
            
            # Step 2: Now that GPU memory is available, load parameters
            logging.info(f"All GPUs now below {self.memory_threshold}% threshold, loading parameters to GPU...")
            self.load_parameters_to_gpu()
            
            logging.info("GPU memory management complete - parameters loaded to GPU, ready for training")
            
        except Exception as e:
            logging.error(f"GPU memory management failed: {e}")
            # Continue with training even if management fails