#!/usr/bin/env python3
"""
SGLangRolloutActor - Complete cherry-pick from main VERL's SGLangRollout

This module provides a Ray actor wrapper around main VERL's complete SGLangRollout
implementation, preserving all 37 methods and full BaseRollout interface compatibility.

Key features:
- Complete BaseRollout interface: resume(), release(), update_weights(), generate_sequences()
- Ray actor wrapper for Verl-GUI compatibility  
- Full SGLangRollout functionality: multi-turn, tools, interactions, multimodal
- Compatible with Verl-GUI's RolloutService and RolloutOrchestrator
"""

import asyncio
import logging
import os
from pathlib import Path
import ray
import torch
import torch.distributed as dist
from typing import Dict, Any, Generator, Optional
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from verl.protocol import DataProto
from verl.single_controller.base.worker import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.config import ModelConfig as HFModelConfig
from verl.workers.rollout.config import RolloutConfig

# Import complete SGLangRollout from cherry-picked module
try:
    from verl.workers.rollout.sglang_rollout.sglang_rollout import SGLangRollout
    SGLANG_AVAILABLE = True
except ImportError:
    SGLangRollout = None
    SGLANG_AVAILABLE = False

logger = logging.getLogger(__name__)


@ray.remote(num_gpus=1)
class SGLangRolloutActor(Worker):
    """
    Ray Actor wrapper for complete SGLangRollout implementation.
    
    This actor provides the full BaseRollout interface with all 37 methods
    from main VERL's SGLangRollout, wrapped for Verl-GUI's Ray architecture.
    
    Key BaseRollout interface methods:
    - async def resume(tags: list[str])
    - async def release()  
    - async def update_weights(weights: Generator[...])
    - def generate_sequences(prompts: DataProto) -> DataProto
    """
    
    def __init__(
        self, 
        model_path: str, 
        config: RolloutConfig, 
        tokenizer_path: Optional[str] = None,
        trust_remote_code: bool = True
    ):
        """Initialize SGLang rollout actor with complete SGLangRollout implementation
        
        Args:
            model_path: Path to the model
            config: Rollout configuration with SGLang-specific settings
            tokenizer_path: Path to tokenizer (defaults to model_path) 
            trust_remote_code: Whether to trust remote code
        """
        # Initialize Worker for environment variables
        super().__init__()
        
        if not SGLANG_AVAILABLE:
            raise ImportError(
                "SGLang not available. Install with: pip install sglang[all]"
            )
        
        # Initialize distributed if needed
        if not dist.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            device_name = "cuda"
            nccl_backend = "nccl"
            dist.init_process_group(
                backend=f"cpu:gloo,{device_name}:{nccl_backend}",
                rank=rank,
                world_size=world_size,
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )
        
        # Initialize device mesh for tensor parallelism
        tp_size = config.tensor_model_parallel_size
        world_size = dist.get_world_size()
        dp_size = world_size // tp_size
        assert world_size % tp_size == 0, (
            f"rollout world size: {world_size} is not divisible by tp size: {tp_size}"
        )
        self.device_mesh = init_device_mesh(
            "cuda", 
            mesh_shape=(dp_size, tp_size), 
            mesh_dim_names=("dp", "tp")
        )
        
        # Create HFModelConfig compatible with SGLangRollout
        model_config = HFModelConfig(
            local_path=model_path,
            trust_remote_code=trust_remote_code
        )
        
        # Initialize complete SGLangRollout implementation
        self.sglang_rollout = SGLangRollout(
            config=config,
            model_config=model_config,
            device_mesh=self.device_mesh
        )
        
        logger.info(f"SGLangRolloutActor initialized with model: {model_path}")
    
    # ==================== BaseRollout Interface Methods ====================
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def resume(self, tags: list[str]):
        """Resume rollout weights or kv cache in GPU memory.
        
        Args:
            tags: weights or kv_cache.
        """
        return await self.sglang_rollout.resume(tags)
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def release(self):
        """Release weights and kv cache in GPU memory."""
        return await self.sglang_rollout.release()
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    async def update_weights(
        self, 
        weights: Generator[tuple[str, torch.Tensor], None, None], 
        **kwargs
    ):
        """Update the weights of the rollout model.
        
        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        return await self.sglang_rollout.update_weights(weights, **kwargs)
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generate sequences using complete SGLangRollout implementation.
        
        Args:
            prompts: Input prompts as DataProto
            
        Returns:
            DataProto: Generated sequences with full SGLang functionality
        """
        return self.sglang_rollout.generate_sequences(prompts, **kwargs)
    
    # ==================== Verl-GUI Compatibility Methods ====================
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint via SGLang's update_weights mechanism
        
        Args:
            checkpoint_path: Path to checkpoint directory
            
        Returns:
            Success status
        """
        try:
            # Load checkpoint and convert to weight generator
            from pathlib import Path
            import torch
            
            checkpoint_path = Path(checkpoint_path)
            logger.info(f"Loading checkpoint: {checkpoint_path}")
            
            # Determine format and load accordingly
            if checkpoint_path.is_dir():
                state_dict = self._load_hf_checkpoint(checkpoint_path)
            elif checkpoint_path.suffix == '.pt':
                if not checkpoint_path.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
                state_dict = torch.load(str(checkpoint_path), map_location='cpu')
            else:
                raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
            
            logger.info(f"Loaded {len(state_dict)} parameters from checkpoint")
            
            # Use SGLang's update_weights with generator
            def weight_generator():
                for name, tensor in state_dict.items():
                    yield name, tensor
            
            # Call async method with event loop
            loop = asyncio.get_event_loop()
            loop.run_until_complete(self.update_weights(weight_generator()))
            
            logger.info(f"Successfully loaded checkpoint: {checkpoint_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint {checkpoint_path}: {e}")
            return False
    
    def _load_hf_checkpoint(self, checkpoint_dir: Path) -> dict[str, torch.Tensor]:
        """Load HuggingFace checkpoint from directory"""
        import json
        from safetensors import safe_open
        
        # Load index file
        index_file = checkpoint_dir / "model.safetensors.index.json"
        with open(index_file, 'r') as f:
            index_data = json.load(f)
        
        # Get weight map and shard files
        weight_map = index_data["weight_map"]
        shard_files = sorted(set(weight_map.values()))
        
        logger.info(f"Loading {len(shard_files)} shard files from {checkpoint_dir}")
        
        # Load all shards
        state_dict = {}
        for shard_file in shard_files:
            shard_path = checkpoint_dir / shard_file
            logger.info(f"  Loading shard: {shard_file}")
            
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                keys_in_shard = [k for k, v in weight_map.items() if v == shard_file]
                for key in keys_in_shard:
                    state_dict[key] = f.get_tensor(key)
        
        logger.info(f"Loaded {len(state_dict)} parameters from checkpoint")
        return state_dict
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL) 
    def get_worker_info(self) -> Dict[str, Any]:
        """Get worker information for debugging"""
        return {
            'worker_type': 'SGLangRolloutActor',
            'backend': 'sglang', 
            'architecture_mode': 'complete_cherry_pick',
            'has_sglang_engine': hasattr(self.sglang_rollout, '_engine'),
            'config_name': self.sglang_rollout.config.name if hasattr(self.sglang_rollout.config, 'name') else 'sglang',
        }
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_generate_sequences(self):
        """Prepare for sequence generation"""
        # SGLang handles preparation internally 
        pass
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_generate_sequences(self):
        """Finish sequence generation"""
        # SGLang handles cleanup internally
        pass
    
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def is_ready(self) -> bool:
        """Check if the SGLang actor is ready for inference"""
        return hasattr(self.sglang_rollout, '_engine') and self.sglang_rollout._engine is not None


def create_sglang_rollout_actor(
    model_path: str,
    config: RolloutConfig, 
    tokenizer_path: Optional[str] = None,
    trust_remote_code: bool = True,
    **kwargs
) -> SGLangRolloutActor:
    """Factory function to create SGLangRolloutActor
    
    Args:
        model_path: Path to the model
        config: Rollout configuration
        tokenizer_path: Path to tokenizer (defaults to model_path)
        trust_remote_code: Whether to trust remote code
        **kwargs: Additional arguments
        
    Returns:
        SGLangRolloutActor: Initialized Ray actor
    """
    return SGLangRolloutActor.remote(
        model_path=model_path,
        config=config,
        tokenizer_path=tokenizer_path,
        trust_remote_code=trust_remote_code
    )


def is_sglang_available() -> bool:
    """Check if SGLang is available for import"""
    return SGLANG_AVAILABLE