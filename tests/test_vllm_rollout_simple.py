#!/usr/bin/env python3
"""
Test script for vLLM rollout worker with correct configuration.
Step 1: Setup correct configuration
"""

import os
import sys
from omegaconf import OmegaConf

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def create_config():
    """Create configuration matching production settings"""
    
    config = OmegaConf.create({
        "data": {
            "max_prompt_length": 64000,
            "max_response_length": 8192
        },
        
        "worker": {
            "actor": {
                "model": {
                    "model_path": "Qwen/Qwen2.5-VL-3B-Instruct",
                    "trust_remote_code": True
                },
                "micro_batch_size_per_device_for_experience": 1
            },
            
            "rollout": {
                "temperature": 1.0,
                "n": 5,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.6,
                "enable_dynamic_padding": True,
                
                "val_override_config": {
                    "temperature": 1.0,  # Match training temperature
                    "n": 1
                }
            }
        },
        
        "env": {
            "num_envs": 1,
            "max_steps": 15
        },
        
        "trainer": {
            "n_gpus_per_node": 1,
            "nnodes": 1
        }
    })
    
    # Set rollout lengths from data config
    config.worker.rollout.prompt_length = config.data.max_prompt_length
    config.worker.rollout.response_length = config.data.max_response_length
    
    return config


def main():
    config = create_config()
    print("Configuration created:")
    print(OmegaConf.to_yaml(config))


if __name__ == "__main__":
    main()