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
"""
Offline FSDP checkpoint merger for Verl-GUI.
Merges sharded FSDP checkpoints into a single model.pt file.

Features:
- Parallel loading of checkpoint shards using ThreadPoolExecutor
- Progress tracking with tqdm
- Automatic detection of replicated vs sharded parameters
- Support for DTensor and non-DTensor checkpoints
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.distributed._tensor import Placement, Shard
from tqdm import tqdm

try:
    # for torch 2.5+
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor


def merge_fsdp_checkpoint(checkpoint_dir: str, output_dir: Optional[str] = None) -> str:
    """
    Merge FSDP sharded checkpoints into a single model.pt file.
    
    Args:
        checkpoint_dir: Directory containing FSDP checkpoint shards
        output_dir: Output directory for merged checkpoint. If None, uses checkpoint_dir/merged
        
    Returns:
        Path to the merged model.pt file
    """
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Set output directory
    if output_dir is None:
        output_path = checkpoint_path / "merged"
    else:
        output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all model shards
    model_shards = sorted(checkpoint_path.glob("model_world_size_*_rank_*.pt"))
    if not model_shards:
        raise FileNotFoundError(f"No FSDP model shards found in {checkpoint_dir}")
    
    # Extract world size from filename
    world_size = int(model_shards[0].name.split("_")[3])
    num_shards = len(model_shards)
    
    logging.info(f"Found {num_shards} FSDP shards with world_size={world_size}")
    
    # Verify we have all expected shards
    expected_ranks = set(range(world_size))
    found_ranks = set()
    for shard in model_shards:
        rank = int(shard.name.split("_")[5].replace(".pt", ""))
        found_ranks.add(rank)
    
    missing_ranks = expected_ranks - found_ranks
    if missing_ranks:
        logging.error(f"Missing shards for ranks: {sorted(missing_ranks)}")
        logging.error(f"Found shards for ranks: {sorted(found_ranks)}")
        raise FileNotFoundError(f"Only found {num_shards} shards but expected {world_size}")
    
    # Load rank 0 to get device mesh info
    rank0_state_dict = torch.load(model_shards[0], map_location="cpu", weights_only=False)
    
    # Extract device mesh information
    mesh_shape, placements = _extract_device_mesh_info(rank0_state_dict, world_size)
    logging.info(f"Device mesh shape: {mesh_shape}, DTensor detected: {placements is not None}")
    
    # Load and merge all shards
    merged_state_dict = _load_and_merge_shards(model_shards, mesh_shape, placements)
    
    # Save merged checkpoint
    model_path = output_path / "model.pt"
    logging.info(f"Saving merged checkpoint to {model_path}")
    torch.save(merged_state_dict, model_path)
    
    # Create success marker
    success_path = output_path / "merge.SUCCESS"
    with open(success_path, 'w') as f:
        f.write(f"Merged checkpoint saved at {model_path}\n")
        f.write(f"Total parameters: {len(merged_state_dict)}\n")
    
    logging.info(f"Successfully merged {num_shards} shards into {model_path}")
    return str(model_path)


def _extract_device_mesh_info(state_dict: Dict, world_size: int) -> Tuple[Tuple[int, ...], Optional[Dict]]:
    """
    Extract device mesh shape and DTensor placement info from state dict.
    
    Returns:
        mesh_shape: Tuple describing the device mesh shape
        placements: Dict of parameter name to placement info, or None if not DTensor
    """
    # Check if this is a DTensor checkpoint
    placements = {}
    mesh_shape = None
    
    for key, value in state_dict.items():
        if isinstance(value, DTensor):
            # Extract mesh shape from first DTensor
            if mesh_shape is None:
                device_mesh = value.device_mesh
                mesh = device_mesh.mesh.shape
                mesh_dim_names = device_mesh.mesh_dim_names
                
                # Determine mesh shape based on dimensions
                if len(mesh_dim_names) == 1:  # Pure FSDP
                    mesh_shape = (world_size,)
                else:  # HSDP or other multi-dim
                    mesh_shape = tuple(mesh)
            
            # Store placement info for this parameter
            param_placements = tuple(value.placements)
            # For HSDP, we may need to skip the first dimension
            if len(mesh_dim_names) > 1 and mesh_dim_names[0] in ("dp", "ddp"):
                param_placements = param_placements[1:]
            placements[key] = param_placements
            
    if mesh_shape is None:
        # Non-DTensor checkpoint
        mesh_shape = (world_size,)
        placements = None
    
    return mesh_shape, placements


def _load_and_merge_shards(
    shard_paths: List[Path],
    mesh_shape: Tuple[int, ...],
    placements: Optional[Dict]
) -> Dict[str, torch.Tensor]:
    """
    Load all shards and merge them into a single state dict.

    Args:
        shard_paths: List of paths to shard files
        mesh_shape: Shape of the device mesh
        placements: DTensor placement info if available

    Returns:
        Merged state dictionary
    """
    # Load all shards in parallel for better performance
    num_shards = len(shard_paths)
    logging.info(f"Loading {num_shards} shards in parallel...")
    logging.info(f"Shard paths: {[p.name for p in shard_paths]}")

    state_dicts = [None] * num_shards

    def load_single_shard(idx: int, shard_path: Path, state_dicts: List):
        """Load a single shard file."""
        state_dict = torch.load(shard_path, map_location="cpu", weights_only=False)
        state_dicts[idx] = state_dict
        return state_dict

    # Use ThreadPoolExecutor for parallel loading
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count())) as executor:
        futures = [
            executor.submit(load_single_shard, idx, shard_path, state_dicts)
            for idx, shard_path in enumerate(shard_paths)
        ]
        # Wait for all loading tasks to complete with progress bar
        for future in tqdm(futures, desc=f"Loading {num_shards} FSDP shards", total=num_shards):
            future.result()
    
    # Get all parameter names from first shard
    param_names = list(state_dicts[0].keys())
    
    # Merge parameters
    merged_state_dict = {}
    for param_name in param_names:
        # Collect parameter shards
        param_shards = []
        for state_dict in state_dicts:
            tensor = state_dict[param_name]
            if isinstance(tensor, DTensor):
                # Extract local tensor from DTensor
                param_shards.append(tensor._local_tensor)
            else:
                param_shards.append(tensor)
        
        # Check if all shards are identical (replicated parameter)
        # This is especially important for vision model parameters
        if len(param_shards) > 1 and all(torch.equal(param_shards[0], shard) for shard in param_shards[1:]):
            logging.info(f"Parameter {param_name} is replicated across all shards, using first shard only")
            merged_param = param_shards[0]
        elif placements and param_name in placements:
            placement = placements[param_name][0]  # Assume single placement for now
            merged_param = _merge_by_placement(param_shards, placement)
        else:
            # Default: concatenate along first dimension
            # Add debug info for vision parameters
            if "vision" in param_name or "patch_embed" in param_name:
                logging.info(f"Merging vision parameter {param_name}: shape {param_shards[0].shape} x {len(param_shards)} shards")
            merged_param = torch.cat(param_shards, dim=0)
        
        merged_state_dict[param_name] = merged_param.contiguous()
    
    # Clean up memory
    del state_dicts
    
    return merged_state_dict


def _merge_by_placement(tensors: List[torch.Tensor], placement: Placement) -> torch.Tensor:
    """Merge tensors based on DTensor placement."""
    if placement.is_replicate():
        # All shards are identical, just return the first one
        return tensors[0]
    elif placement.is_shard():
        # Concatenate along the sharding dimension
        return torch.cat(tensors, dim=placement.dim)
    else:
        raise NotImplementedError(f"Unsupported placement type: {placement}")