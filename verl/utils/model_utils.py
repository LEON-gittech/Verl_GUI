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
Utilities to create common models
"""

import os
from functools import lru_cache
from typing import Optional, Tuple, Dict, Set, List, Any, Union
import logging

import torch
import torch.distributed as dist
from torch import nn


@lru_cache
def is_rank0() -> int:
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def print_gpu_memory_usage(prefix: str = "GPU memory usage") -> None:
    """Report the current GPU VRAM usage."""
    if is_rank0():
        free_mem, total_mem = torch.cuda.mem_get_info()
        print(f"{prefix}: {(total_mem - free_mem) / (1024**3):.2f} GB / {total_mem / (1024**3):.2f} GB.")


def _get_model_size(model: nn.Module, scale: str = "auto") -> Tuple[float, str]:
    """Compute the model size."""
    n_params = sum(p.numel() for p in model.parameters())

    if scale == "auto":
        if n_params > 1e9:
            scale = "B"
        elif n_params > 1e6:
            scale = "M"
        elif n_params > 1e3:
            scale = "K"
        else:
            scale = ""

    if scale == "B":
        n_params = n_params / 1e9
    elif scale == "M":
        n_params = n_params / 1e6
    elif scale == "K":
        n_params = n_params / 1e3
    elif scale == "":
        pass
    else:
        raise NotImplementedError(f"Unknown scale {scale}.")

    return n_params, scale


def print_model_size(model: nn.Module, name: Optional[str] = None) -> None:
    """Print the model size."""
    if is_rank0():
        n_params, scale = _get_model_size(model, scale="auto")
        if name is None:
            name = model.__class__.__name__

        print(f"{name} contains {n_params:.2f}{scale} parameters.")

def transform_checkpoint_keys(state_dict: Dict[str, torch.Tensor], 
                             mode: str = "hf_to_vllm",
                             fuse_qkv: bool = False) -> Dict[str, torch.Tensor]:
    """Transform checkpoint keys between different formats.
    
    Args:
        state_dict: Dictionary of parameter names to tensors
        mode: Transformation mode
            - "hf_to_vllm": HuggingFace checkpoint to vLLM model format
              (adds language_model prefix for LM params, keeps visual as-is)
        fuse_qkv: Whether to fuse q/k/v and gate/up projections (False for vLLM!)
            - "vllm_to_hf": vLLM model to HuggingFace checkpoint format  
              (removes language_model prefix where present)
            - "hf_to_qwen": HuggingFace checkpoint to Qwen model format
              (adds model.language_model for LM params, model. prefix for visual)
    
    Returns:
        Transformed state_dict with updated keys
    
    Key transformations:
    HF format -> vLLM format:
        model.layers.X... -> language_model.model.layers.X...
        model.embed_tokens... -> language_model.model.embed_tokens...
        lm_head... -> language_model.lm_head...
        visual... -> visual... (unchanged for vLLM)
        
        Weight fusion (only if fuse_qkv=True):
        - q_proj, k_proj, v_proj -> qkv_proj (concatenated)
        - gate_proj, up_proj -> gate_up_proj (concatenated)
        Note: vLLM requires fuse_qkv=False as it handles fusion internally!
    
    HF format -> Qwen format:
        model.layers.X... -> model.language_model.layers.X...
        model.embed_tokens... -> model.language_model.embed_tokens...
        lm_head... -> lm_head... (unchanged for Qwen)
        visual... -> model.visual... (add model. prefix for Qwen)
    """
    transformed = {}
    
    if mode == "hf_to_vllm":
        # First pass: transform all keys
        for key, value in state_dict.items():
            # Handle visual parameters - keep as-is for vLLM
            if key.startswith("visual."):
                transformed[key] = value
            # Transform lm_head - vLLM expects language_model.lm_head
            elif key.startswith("lm_head."):
                new_key = f"language_model.{key}"
                transformed[new_key] = value
            # Transform model.* parameters - vLLM expects language_model.model.*
            elif key.startswith("model."):
                new_key = key.replace("model.", "language_model.model.", 1)
                transformed[new_key] = value
            else:
                # Keep other keys as-is
                transformed[key] = value
        
        # Second pass: handle weight fusion on transformed keys (only if requested)
        # Note: vLLM handles fusion internally, so fuse_qkv should be False for vLLM
        if fuse_qkv:
            qkv_weights = {}  # layer_idx -> {q, k, v}
            qkv_biases = {}   # layer_idx -> {q, k, v}
            gate_up_weights = {}  # layer_idx -> {gate, up}
            keys_to_remove = []
            
            for key, value in list(transformed.items()):
                # Check for attention projections that need fusion
                if ".self_attn.q_proj.weight" in key or ".self_attn.k_proj.weight" in key or ".self_attn.v_proj.weight" in key:
                    # Extract layer index
                    parts = key.split('.')
                    layer_idx = None
                    for i, part in enumerate(parts):
                        if part == 'layers' and i + 1 < len(parts):
                            layer_idx = parts[i + 1]
                            break
                    
                    if layer_idx is not None:
                        if layer_idx not in qkv_weights:
                            qkv_weights[layer_idx] = {}
                        
                        if "q_proj.weight" in key:
                            qkv_weights[layer_idx]['q'] = value
                            keys_to_remove.append(key)
                        elif "k_proj.weight" in key:
                            qkv_weights[layer_idx]['k'] = value
                            keys_to_remove.append(key)
                        elif "v_proj.weight" in key:
                            qkv_weights[layer_idx]['v'] = value
                            keys_to_remove.append(key)
                
                # Check for attention biases that need fusion
                elif ".self_attn.q_proj.bias" in key or ".self_attn.k_proj.bias" in key or ".self_attn.v_proj.bias" in key:
                    # Extract layer index
                    parts = key.split('.')
                    layer_idx = None
                    for i, part in enumerate(parts):
                        if part == 'layers' and i + 1 < len(parts):
                            layer_idx = parts[i + 1]
                            break
                    
                    if layer_idx is not None:
                        if layer_idx not in qkv_biases:
                            qkv_biases[layer_idx] = {}
                        
                        if "q_proj.bias" in key:
                            qkv_biases[layer_idx]['q'] = value
                            keys_to_remove.append(key)
                        elif "k_proj.bias" in key:
                            qkv_biases[layer_idx]['k'] = value
                            keys_to_remove.append(key)
                        elif "v_proj.bias" in key:
                            qkv_biases[layer_idx]['v'] = value
                            keys_to_remove.append(key)
                
                # Check for MLP projections that need fusion
                elif ".mlp.gate_proj.weight" in key or ".mlp.up_proj.weight" in key:
                    # Extract layer index
                    parts = key.split('.')
                    layer_idx = None
                    for i, part in enumerate(parts):
                        if part == 'layers' and i + 1 < len(parts):
                            layer_idx = parts[i + 1]
                            break
                    
                    if layer_idx is not None:
                        if layer_idx not in gate_up_weights:
                            gate_up_weights[layer_idx] = {}
                        
                        if "gate_proj.weight" in key:
                            gate_up_weights[layer_idx]['gate'] = value
                            keys_to_remove.append(key)
                        elif "up_proj.weight" in key:
                            gate_up_weights[layer_idx]['up'] = value
                            keys_to_remove.append(key)
        
            # Remove the individual projection keys that will be fused
            logging.info(f"Removing {len(keys_to_remove)} individual projection keys for fusion")
            for key in keys_to_remove:
                del transformed[key]
        
            # Create fused qkv weights
            logging.info(f"Creating fused weights for {len(qkv_weights)} layers (qkv)")
            for layer_idx, weights in qkv_weights.items():
                if 'q' in weights and 'k' in weights and 'v' in weights:
                    # Concatenate q, k, v weights along dim 0
                    fused_weight = torch.cat([weights['q'], weights['k'], weights['v']], dim=0)
                    fused_key = f"language_model.model.layers.{layer_idx}.self_attn.qkv_proj.weight"
                    transformed[fused_key] = fused_weight
        
            # Create fused qkv biases
            for layer_idx, biases in qkv_biases.items():
                if 'q' in biases and 'k' in biases and 'v' in biases:
                    # Concatenate q, k, v biases
                    fused_bias = torch.cat([biases['q'], biases['k'], biases['v']], dim=0)
                    fused_key = f"language_model.model.layers.{layer_idx}.self_attn.qkv_proj.bias"
                    transformed[fused_key] = fused_bias
        
            # Create fused gate_up weights
            logging.info(f"Creating fused weights for {len(gate_up_weights)} layers (gate_up)")
            for layer_idx, weights in gate_up_weights.items():
                if 'gate' in weights and 'up' in weights:
                    # Concatenate gate and up weights along dim 0
                    fused_weight = torch.cat([weights['gate'], weights['up']], dim=0)
                    fused_key = f"language_model.model.layers.{layer_idx}.mlp.gate_up_proj.weight"
                    transformed[fused_key] = fused_weight
            
            logging.info(f"After fusion: {len(transformed)} total keys")
                
    elif mode == "hf_to_qwen":
        # Special mode for comparing with Qwen models that have model.visual prefix
        for key, value in state_dict.items():
            # Handle visual parameters - add model. prefix for Qwen
            if key.startswith("visual."):
                new_key = f"model.{key}"
                transformed[new_key] = value
            # Transform lm_head - Qwen expects it at root level
            elif key.startswith("lm_head."):
                # Keep lm_head at root level for Qwen
                transformed[key] = value
            # Transform model.* parameters
            elif key.startswith("model."):
                # Insert language_model after model.
                new_key = key.replace("model.", "model.language_model.", 1)
                transformed[new_key] = value
            else:
                # Keep other keys as-is
                transformed[key] = value
                
    elif mode == "vllm_to_hf":
        for key, value in state_dict.items():
            # Handle visual parameters (no transformation needed)
            if key.startswith("visual."):
                transformed[key] = value
            # Transform language_model.lm_head back to lm_head
            elif key.startswith("language_model.lm_head."):
                new_key = key.replace("language_model.lm_head.", "lm_head.", 1)
                transformed[new_key] = value
            # Transform language_model.model.* back to model.*
            elif key.startswith("language_model.model."):
                new_key = key.replace("language_model.model.", "model.", 1)
                transformed[new_key] = value
            else:
                # Keep other keys as-is
                transformed[key] = value
    else:
        raise ValueError(f"Unknown transformation mode: {mode}")
    
    logging.info(f"Transformed {len(state_dict)} keys to {len(transformed)} keys using mode {mode}")
    logging.info(f"Sample transformations (first 5):")
    
    # Show sample transformations for debugging
    sample_count = 0
    for old_key in list(state_dict.keys())[:100]:
        new_key = None
        for k in transformed.keys():
            if transformed[k] is state_dict[old_key] and k != old_key:
                new_key = k
                break
        if new_key and sample_count < 5:
            logging.info(f"  {old_key} → {new_key}")
            sample_count += 1
    
    return transformed


def calculate_state_dict_l2_distance(state_dict1: Dict[str, torch.Tensor], 
                                     state_dict2: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Calculate L2 distance between corresponding parameters in two state dicts.
    
    Args:
        state_dict1: First state dict (e.g., checkpoint)
        state_dict2: Second state dict (e.g., model parameters)
        
    Returns:
        Dictionary with L2 distance statistics:
        - total_distance: Sum of L2 distances across all matching parameters
        - avg_distance: Average L2 distance per parameter
        - matched_params: Number of parameters that exist in both state dicts
        - dict1_params: Total parameters in first state dict
        - dict2_params: Total parameters in second state dict
        - per_param_distances: Dict of parameter name to L2 distance
    """
    total_distance = 0.0
    matched_params = 0
    per_param_distances = {}
    
    for name in state_dict1.keys():
        if name in state_dict2:
            param1 = state_dict1[name].float().cpu()
            param2 = state_dict2[name].float().cpu()
            l2_dist = torch.norm(param1 - param2, p=2).item()
            total_distance += l2_dist
            matched_params += 1
            per_param_distances[name] = l2_dist
    
    return {
        "total_distance": total_distance,
        "avg_distance": total_distance / matched_params if matched_params > 0 else 0.0,
        "matched_params": matched_params,
        "dict1_params": len(state_dict1),
        "dict2_params": len(state_dict2),
        "per_param_distances": per_param_distances
    }


def verify_checkpoint_params(ref_model, checkpoint, transform_mode: Optional[str] = None) -> Dict[str, Any]:
    """Verify checkpoint parameters against a reference model with L2 distance analysis.
    
    This function compares a checkpoint against a reference model, optionally transforming
    the checkpoint keys to match the reference model format (e.g., HF to vLLM).
    
    Args:
        ref_model: Reference model - either a path to HF checkpoint directory or state_dict directly
        checkpoint: Checkpoint to verify - either a path to HF checkpoint directory or state_dict directly  
        transform_mode: Optional transformation mode for checkpoint keys:
            - "hf_to_vllm": Transform HuggingFace checkpoint to vLLM format
            - "vllm_to_hf": Transform vLLM checkpoint to HuggingFace format
            - None: No transformation, compare as-is
        
    Returns:
        Dictionary with verification results:
            - ref_keys: Set of keys in reference model
            - checkpoint_keys: Set of keys in checkpoint (after transformation)
            - matched_keys: Keys present in both
            - missing_in_checkpoint: Keys in ref but not in checkpoint
            - extra_in_checkpoint: Keys in checkpoint but not in ref
            - shape_mismatches: Dict of parameter names with shape mismatches
            - params_changed: Number of parameters with different values
            - params_unchanged: Number of parameters with same values
            - l2_distance: Total L2 distance between matched parameters
            - l2_distance_details: Detailed L2 analysis per parameter
            - verification_passed: Overall verification status
    """
    from pathlib import Path
    
    def load_state_dict(model_or_path):
        """Helper to load state_dict from path or return as-is if already a dict."""
        if isinstance(model_or_path, dict):
            return model_or_path
        elif isinstance(model_or_path, (str, Path)):
            path = Path(model_or_path)
            if not path.is_dir():
                raise ValueError(f"Only HuggingFace directory format is supported, got file: {path}")
            
            # HuggingFace format - load from directory (safetensors format)
            import json
            from safetensors import safe_open
            
            index_file = path / "model.safetensors.index.json"
            if not index_file.exists():
                raise FileNotFoundError(f"Required file model.safetensors.index.json not found in {path}")
            
            with open(index_file, 'r') as f:
                index_data = json.load(f)
            
            weight_map = index_data["weight_map"]
            shard_files = sorted(set(weight_map.values()))
            
            state_dict = {}
            for shard_file in shard_files:
                shard_path = path / shard_file
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    keys_in_shard = [k for k, v in weight_map.items() if v == shard_file]
                    for key in keys_in_shard:
                        state_dict[key] = f.get_tensor(key)
            return state_dict
        else:
            raise ValueError(f"Invalid input type: {type(model_or_path)}")
    
    # Load reference model and checkpoint
    ref_state_dict = load_state_dict(ref_model)
    checkpoint_state_dict = load_state_dict(checkpoint)
    
    logging.info(f"Reference model: {len(ref_state_dict)} parameters")
    logging.info(f"Checkpoint (before transform): {len(checkpoint_state_dict)} parameters")
    
    # Apply transformation if specified
    if transform_mode:
        logging.info(f"Applying transformation: {transform_mode}")
        checkpoint_state_dict = transform_checkpoint_keys(checkpoint_state_dict, mode=transform_mode)
        logging.info(f"Checkpoint (after transform): {len(checkpoint_state_dict)} parameters")
    
    # Get key sets
    ref_keys = set(ref_state_dict.keys())
    checkpoint_keys = set(checkpoint_state_dict.keys())
    matched_keys = ref_keys & checkpoint_keys
    missing_in_checkpoint = ref_keys - checkpoint_keys
    extra_in_checkpoint = checkpoint_keys - ref_keys
    
    logging.info(f"Key matching: {len(matched_keys)} matched, {len(missing_in_checkpoint)} missing, {len(extra_in_checkpoint)} extra")
    
    results = {
        "ref_keys": ref_keys,
        "checkpoint_keys": checkpoint_keys,
        "matched_keys": matched_keys,
        "missing_in_checkpoint": missing_in_checkpoint,
        "extra_in_checkpoint": extra_in_checkpoint
    }
    
    # Compare matched parameters
    shape_mismatches = {}
    params_changed = 0
    params_unchanged = 0
    l2_distance_squared = 0.0
    param_l2_distances = {}
    
    for name in matched_keys:
        ref_param = ref_state_dict[name]
        checkpoint_param = checkpoint_state_dict[name]
        
        # Check shapes
        if ref_param.shape != checkpoint_param.shape:
            shape_mismatches[name] = {
                "ref_shape": ref_param.shape,
                "checkpoint_shape": checkpoint_param.shape
            }
            logging.warning(f"Shape mismatch for {name}: ref {ref_param.shape} vs checkpoint {checkpoint_param.shape}")
        else:
            # Compare values
            ref_param_cpu = ref_param.cpu() if hasattr(ref_param, 'cpu') else ref_param
            checkpoint_param_cpu = checkpoint_param.cpu() if hasattr(checkpoint_param, 'cpu') else checkpoint_param
            
            # Calculate L2 distance
            diff = checkpoint_param_cpu - ref_param_cpu
            param_l2 = torch.norm(diff, p=2).item()
            param_l2_distances[name] = param_l2
            l2_distance_squared += param_l2 ** 2
            
            # Check if values are close
            if torch.allclose(ref_param_cpu, checkpoint_param_cpu, rtol=1e-5, atol=1e-8):
                params_unchanged += 1
            else:
                params_changed += 1
    
    l2_distance = l2_distance_squared ** 0.5
    
    # Log some missing/extra keys for debugging
    if missing_in_checkpoint:
        sample_missing = list(missing_in_checkpoint)[:5]
        logging.warning(f"Sample keys missing in checkpoint: {sample_missing}")
    
    if extra_in_checkpoint:
        sample_extra = list(extra_in_checkpoint)[:5]
        logging.warning(f"Sample extra keys in checkpoint: {sample_extra}")
    
    # Find top changed parameters
    sorted_params = sorted(param_l2_distances.items(), key=lambda x: x[1], reverse=True)
    top_changed = sorted_params[:5] if sorted_params else []
    
    # Determine verification status
    verification_passed = (
        len(shape_mismatches) == 0 and  # No shape mismatches
        params_changed > 0 and  # Some parameters should be different
        len(matched_keys) > 0  # At least some keys matched
    )
    
    logging.info(f"Verification results:")
    logging.info(f"  {'✅' if verification_passed else '❌'} Overall status: {'PASSED' if verification_passed else 'FAILED'}")
    logging.info(f"  📊 Parameters changed: {params_changed}")
    logging.info(f"  ⚪ Parameters unchanged: {params_unchanged}")
    logging.info(f"  📏 Total L2 distance: {l2_distance:.8f}")
    
    if top_changed:
        logging.info(f"  📈 Top 5 parameters with largest L2 distance:")
        for name, l2_dist in top_changed:
            logging.info(f"    {name}: {l2_dist:.6f}")
    
    results.update({
        "shape_mismatches": shape_mismatches,
        "params_changed": params_changed,
        "params_unchanged": params_unchanged,
        "l2_distance": l2_distance,
        "l2_distance_details": {
            "matched_params": len(matched_keys),
            "total_params": len(ref_keys),
            "per_param_l2": param_l2_distances
        },
        "verification_passed": verification_passed
    })
    
    # Cleanup
    del ref_state_dict
    del checkpoint_state_dict
    
    return results
