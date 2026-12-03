#!/usr/bin/env python3
"""
Test script to compare local checkpoint with Qwen/Qwen2.5-VL-3B-Instruct model.

Supports two checkpoint formats:
1. PyTorch .pt file (single merged checkpoint)
2. HuggingFace format (directory with safetensors/bin files)

Compares model parameters as key-value pairs to check:
1. If all keys from Qwen model are present in local checkpoint
2. If shapes of all parameters match exactly
3. Reports any extra or missing keys

Usage:
    python test_checkpoint_comparison.py /path/to/model.pt
    python test_checkpoint_comparison.py /path/to/huggingface_model_dir/
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Set, Tuple
import sys

# Add parent directory to import verl modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import (
    AutoConfig,
    AutoModelForVision2Seq,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel
)

# Import key transformation utility
from verl.utils.model_utils import transform_checkpoint_keys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_model_from_name(model_name: str, dtype=torch.bfloat16):
    """Load a model from HuggingFace model hub by name.
    
    Args:
        model_name: HuggingFace model name (e.g., "Qwen/Qwen2.5-VL-3B-Instruct")
        dtype: Data type for model weights
        
    Returns:
        Loaded PreTrainedModel instance
    """
    logger.info(f"Loading model from HuggingFace: {model_name}")
    
    # Load tokenizer and config
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True,
    )
    
    model_config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=True,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    
    # Determine the correct auto class
    if type(model_config) in AutoModelForVision2Seq._model_mapping.keys():
        auto_class = AutoModelForVision2Seq
        logger.info("Using AutoModelForVision2Seq for loading")
    else:
        auto_class = AutoModelForCausalLM
        logger.info("Using AutoModelForCausalLM for loading")
    
    # Load model
    model = auto_class.from_pretrained(
        model_name,
        config=model_config,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    
    assert isinstance(model, PreTrainedModel)
    model.tie_weights()
    
    logger.info(f"Successfully loaded model: {model.__class__.__name__}")
    return model


def load_model_from_checkpoint(checkpoint_path: str, dtype=torch.bfloat16):
    """Load a model from local checkpoint path.
    
    Args:
        checkpoint_path: Path to local checkpoint (HuggingFace directory format)
        dtype: Data type for model weights
        
    Returns:
        Loaded PreTrainedModel instance or None if checkpoint is not a full model
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    if not path.is_dir():
        logger.warning(f"Checkpoint is not a directory (might be a .pt file): {checkpoint_path}")
        return None
    
    # Check if it has config.json (full HuggingFace model)
    config_file = path / "config.json"
    if not config_file.exists():
        logger.warning(f"No config.json found, cannot load as full model: {checkpoint_path}")
        return None
    
    logger.info(f"Loading model from local checkpoint: {checkpoint_path}")
    
    # Load config
    config = AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=True)
    
    # Determine the correct auto class
    if type(config) in AutoModelForVision2Seq._model_mapping.keys():
        auto_class = AutoModelForVision2Seq
        logger.info("Using AutoModelForVision2Seq for loading")
    else:
        auto_class = AutoModelForCausalLM
        logger.info("Using AutoModelForCausalLM for loading")
    
    # Load model
    model = auto_class.from_pretrained(
        checkpoint_path,
        config=config,
        torch_dtype=dtype,
        attn_implementation="flash_attention_2",
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    
    assert isinstance(model, PreTrainedModel)
    model.tie_weights()
    
    logger.info(f"Successfully loaded model from checkpoint: {model.__class__.__name__}")
    return model


def load_vllm_model(model_name_or_path: str):
    """Load a vLLM model and return both LLM instance and the underlying model.
    
    Args:
        model_name_or_path: HuggingFace model name or local path
        
    Returns:
        Tuple of (LLM instance, underlying model)
    """
    from vllm import LLM
    
    logger.info(f"Loading vLLM model: {model_name_or_path}")
    
    # Create vLLM instance
    llm = LLM(
        model=model_name_or_path,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=2048,  # Small value for testing
        gpu_memory_utilization=0.4,  # Conservative memory usage
        enforce_eager=True,  # Disable CUDA graph for testing
    )
    
    # Get the underlying model
    model = (llm.llm_engine
            .model_executor.driver_worker.worker
            .model_runner.model)
    
    logger.info("Successfully loaded vLLM model")
    return llm, model


def load_checkpoint_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    """Load state dict from checkpoint file or directory.
    
    Args:
        checkpoint_path: Path to checkpoint (.pt file or HuggingFace directory)
        
    Returns:
        State dict with parameter tensors
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    state_dict = {}
    
    if path.is_dir():
        logger.info(f"Loading state dict from HuggingFace directory: {checkpoint_path}")
        
        # Check for safetensors files
        safetensor_files = list(path.glob("*.safetensors"))
        bin_files = list(path.glob("*.bin"))
        
        if safetensor_files:
            from safetensors import safe_open
            for file_path in sorted(safetensor_files):
                logger.info(f"Loading safetensors file: {file_path.name}")
                with safe_open(file_path, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        state_dict[key] = f.get_tensor(key)
        elif bin_files:
            for file_path in sorted(bin_files):
                logger.info(f"Loading bin file: {file_path.name}")
                file_state_dict = torch.load(file_path, map_location="cpu", weights_only=False)
                state_dict.update(file_state_dict)
        else:
            # Try to load as a complete model
            model = load_model_from_checkpoint(checkpoint_path)
            if model:
                state_dict = model.state_dict()
            else:
                raise ValueError(f"Cannot load state dict from {checkpoint_path}")
    else:
        # Single .pt file
        logger.info(f"Loading state dict from .pt file: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    
    logger.info(f"Loaded state dict with {len(state_dict)} parameters")
    return state_dict


def extract_checkpoint_parameters(checkpoint_path: str, load_full_tensors: bool = False) -> Dict[str, any]:
    """Extract parameter names and shapes/tensors from local checkpoint (supports .pt and HuggingFace format).
    
    Args:
        checkpoint_path: Path to checkpoint file or directory
        load_full_tensors: If True, return full tensors; if False, return only shapes
        
    Returns:
        Dictionary mapping parameter names to either shapes (tuples) or tensors
    """
    # Load state dict using the new function
    state_dict = load_checkpoint_state_dict(checkpoint_path)
    
    # Convert to requested format
    param_dict = {}
    for key, tensor in state_dict.items():
        if isinstance(tensor, torch.Tensor):
            param_dict[key] = tensor if load_full_tensors else tuple(tensor.shape)
        else:
            logger.warning(f"Non-tensor value found for key: {key}")
    
    logger.info(f"Extracted {len(param_dict)} parameters from checkpoint")
    return param_dict


def extract_vllm_model_parameters(model_name_or_path: str = "Qwen/Qwen2.5-VL-3B-Instruct", load_full_tensors: bool = False) -> Dict[str, any]:
    """Extract parameter names and shapes from vLLM model.
    
    This matches the exact logic from rollout actor - instantiates a real vLLM model
    and extracts its state dict structure.
    """
    logger.info(f"Loading vLLM model from: {model_name_or_path}")
    
    try:
        # Use the new load_vllm_model function
        llm, model = load_vllm_model(model_name_or_path)
        
        # Extract state dict from vLLM model
        vllm_state_dict = model.state_dict()
        
        # Convert to parameter dictionary (key -> shape or tensor)
        vllm_params = {}
        for key, tensor in vllm_state_dict.items():
            vllm_params[key] = tensor.detach().cpu() if load_full_tensors else tuple(tensor.shape)
        
        logger.info(f"Extracted {len(vllm_params)} parameters from vLLM model")
        
        # Log some sample keys to show the structure
        sample_keys = list(vllm_params.keys())[:10]
        logger.info(f"Sample vLLM parameter keys: {sample_keys}")
        
        # Show key prefixes
        prefixes = set()
        for key in vllm_params.keys():
            parts = key.split('.')
            if len(parts) >= 2:
                prefix = '.'.join(parts[:2])
                prefixes.add(prefix)
        logger.info(f"vLLM model key prefixes: {sorted(prefixes)[:10]}")
        
        # Cleanup
        del llm
        torch.cuda.empty_cache()
        
        return vllm_params
        
    except ImportError as e:
        logger.error(f"vLLM not installed or import error: {e}")
        logger.info("Falling back to simulated vLLM structure based on expected format")
        
        # Fallback: simulate vLLM structure if vLLM is not installed
        # Load original model using the new function
        model = load_model_from_name(model_name_or_path)
        
        # Get HF model state dict
        hf_state_dict = model.state_dict()
        
        # Transform to vLLM format (fuse_qkv=False for vLLM compatibility)
        vllm_state_dict = transform_checkpoint_keys(hf_state_dict, mode="hf_to_vllm", fuse_qkv=False)
        
        # Convert to parameter dictionary
        vllm_params = {}
        for key, tensor in vllm_state_dict.items():
            vllm_params[key] = tensor if load_full_tensors else tuple(tensor.shape)
        
        logger.info(f"Simulated vLLM structure with {len(vllm_params)} parameters")
        
        # Cleanup
        del model
        torch.cuda.empty_cache()
        
        return vllm_params


def extract_qwen_model_parameters(model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", load_full_tensors: bool = False) -> Dict[str, any]:
    """Extract parameter names and shapes from Qwen model."""
    logger.info(f"Loading Qwen model: {model_name}")
    
    # Load model using the new function
    model = load_model_from_name(model_name)
    
    # Extract key-value pairs (key -> shape or tensor) from model parameters
    param_dict = {}
    for name, param in model.named_parameters():
        param_dict[name] = param.detach().cpu() if load_full_tensors else tuple(param.shape)
    
    # Also include buffers (non-trainable parameters)
    for name, buffer in model.named_buffers():
        param_dict[name] = buffer.detach().cpu() if load_full_tensors else tuple(buffer.shape)
    
    logger.info(f"Extracted {len(param_dict)} parameters from Qwen model")
    return param_dict


def test_vllm_load_weights(checkpoint_path: str, model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    """Test vLLM's load_weights function exactly as used in vllm_rollout_spmd.py
    
    This function replicates the exact load_checkpoint logic from vllm_rollout_spmd.py
    to debug the 'qkqkv_proj' error.
    
    Args:
        checkpoint_path: Path to checkpoint file or directory
        model_name: HuggingFace model name
        
    Returns:
        True if loading succeeded, False otherwise
    """
    print("\n" + "="*80)
    print("Testing vLLM load_weights (replicating vllm_rollout_spmd.py logic)")
    print("="*80)
    
    # Step 1: Load checkpoint (same as vllm_rollout_spmd.py)
    print(f"\n1. Loading checkpoint from: {checkpoint_path}")
    state_dict = load_checkpoint_state_dict(checkpoint_path)
    print(f"   Loaded {len(state_dict)} parameters from checkpoint")
    
    # Step 2: Transform keys (same as vllm_rollout_spmd.py)
    print("\n2. Transforming checkpoint keys to vLLM format...")
    # CRITICAL: Use fuse_qkv=False - vLLM handles weight fusion internally
    state_dict = transform_checkpoint_keys(state_dict, mode="hf_to_vllm", fuse_qkv=False)
    print(f"   After transformation: {len(state_dict)} parameters (no weight fusion)")
    
    # Debug: Show QKV-related keys
    qkv_keys = [k for k in state_dict.keys() if 'qkv' in k.lower()]
    if qkv_keys:
        print(f"\n   Found {len(qkv_keys)} QKV-related keys in transformed checkpoint:")
        for key in qkv_keys[:5]:
            print(f"     - {key}: shape {state_dict[key].shape}")
    
    # Step 3: Initialize vLLM model
    print("\n3. Initializing vLLM model...")
    llm, model = load_vllm_model(model_name)
    
    # Debug: Check what keys the vLLM model expects
    vllm_state = model.state_dict()
    vllm_qkv_keys = [k for k in vllm_state.keys() if 'qkv' in k.lower()]
    if vllm_qkv_keys:
        print(f"\n   vLLM model expects {len(vllm_qkv_keys)} QKV-related keys:")
        for key in vllm_qkv_keys[:5]:
            print(f"     - {key}: shape {vllm_state[key].shape}")
    
    # Step 4: Try to load weights (this is where the error occurs in production)
    print("\n4. Attempting to load weights into vLLM model...")
    
    # Track which parameters are being loaded
    loaded_params = []
    error_details = None
    
    def track_load_weights(weights_iterator):
        """Track and debug weight loading"""
        for name, tensor in weights_iterator:
            # Debug logging for problematic keys
            if "layers.0" in name and "attn" in name:
                print(f"   [DEBUG] Processing key: {name}")
            
            # Check for the problematic qkqkv pattern
            if "qkqkv" in name.lower():
                print(f"   [WARNING] Found 'qkqkv' in key: {name}")
            elif "qkv_proj" in name:
                print(f"   [DEBUG] Found correct 'qkv_proj' in key: {name}")
            
            loaded_params.append(name)
            yield name, tensor
    
    try:
        # Make weight iterator (same as vllm_rollout_spmd.py's _make_weight_iterator)
        weights_iter = track_load_weights(state_dict.items())
        
        # Attempt to load weights (this is where the error occurs)
        model.load_weights(weights_iter)
        
        print(f"\n   ✅ Successfully loaded {len(loaded_params)} parameters!")
        
        # Cleanup
        del llm
        torch.cuda.empty_cache()
        
        print("\n" + "="*80)
        print("Test PASSED: vLLM load_weights succeeded")
        print("="*80)
        return True
        
    except KeyError as e:
        error_details = str(e).strip("'")
        print(f"\n   ❌ KeyError during weight loading: {e}")
        print(f"   Loaded {len(loaded_params)} parameters before error")
        
        # Analyze the error
        print(f"\n   Analyzing error key: {error_details}")
        
        # Check if it's the qkqkv typo
        if "qkqkv" in error_details:
            print("   ⚠️  This appears to be the 'qkqkv' typo bug!")
            print("   vLLM is looking for 'qkqkv_proj' instead of 'qkv_proj'")
            
            # Try to understand what's happening
            print("\n   Debugging the mismatch:")
            
            # Extract layer number from error
            import re
            match = re.search(r'layers\.(\d+)', error_details)
            if match:
                layer_num = match.group(1)
                
                # Show what we have for this layer
                our_layer_keys = [k for k in state_dict.keys() 
                                 if f"layers.{layer_num}" in k and "attn" in k]
                print(f"\n   Keys we provide for layer {layer_num}:")
                for k in sorted(our_layer_keys)[:10]:
                    print(f"     - {k}")
                
                # Check vLLM model's expected keys
                vllm_layer_keys = [k for k in vllm_state.keys() 
                                 if f"layers.{layer_num}" in k and "attn" in k]
                print(f"\n   Keys vLLM expects for layer {layer_num}:")
                for k in sorted(vllm_layer_keys)[:10]:
                    print(f"     - {k}")
        
        print("\n" + "="*80)
        print(f"Test FAILED: {error_details}")
        print("="*80)
        
    except Exception as e:
        print(f"\n   ❌ Unexpected error during weight loading: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n" + "="*80)
        print(f"Test FAILED: {str(e)}")
        print("="*80)
        
    finally:
        # Cleanup on error
        if 'llm' in locals():
            del llm
            torch.cuda.empty_cache()
    
    return False


def analyze_key_patterns(local_keys: Set[str], qwen_keys: Set[str]) -> Dict[str, any]:
    """
    Analyze key patterns to detect potential prefix/suffix differences.
    
    Returns:
        Dictionary with pattern analysis results including:
        - potential_prefix_mappings: Suggested prefix transformations
        - common_suffixes: Common endings between the two sets
        - transformation_matches: Keys that would match after transformation
    """
    analysis = {
        'potential_prefix_mappings': [],
        'common_suffixes': set(),
        'transformation_matches': {},
        'local_prefixes': set(),
        'qwen_prefixes': set()
    }
    
    # Extract common prefixes from each set
    def get_prefixes(keys, max_parts=3):
        prefixes = set()
        for key in keys:
            parts = key.split('.')
            for i in range(1, min(len(parts), max_parts + 1)):
                prefix = '.'.join(parts[:i])
                prefixes.add(prefix)
        return prefixes
    
    analysis['local_prefixes'] = get_prefixes(local_keys)
    analysis['qwen_prefixes'] = get_prefixes(qwen_keys)
    
    # Find potential transformations by comparing key patterns
    local_list = sorted(local_keys)
    qwen_list = sorted(qwen_keys)
    
    # Try to find systematic prefix differences
    # Check if adding a prefix to local keys matches qwen keys
    potential_prefixes_to_add = []
    for prefix in analysis['qwen_prefixes']:
        matches = 0
        total_checked = 0
        for local_key in local_list[:100]:  # Check first 100 keys
            potential_qwen_key = f"{prefix}.{local_key}"
            if potential_qwen_key in qwen_keys:
                matches += 1
            total_checked += 1
        
        if matches > 0:
            match_ratio = matches / total_checked
            potential_prefixes_to_add.append({
                'prefix': prefix,
                'matches': matches,
                'total_checked': total_checked,
                'match_ratio': match_ratio
            })
    
    # Check if removing a prefix from qwen keys matches local keys  
    potential_prefixes_to_remove = []
    for prefix in analysis['qwen_prefixes']:
        matches = 0
        total_checked = 0
        for qwen_key in qwen_list[:100]:  # Check first 100 keys
            if qwen_key.startswith(f"{prefix}."):
                local_key = qwen_key[len(prefix)+1:]
                if local_key in local_keys:
                    matches += 1
            total_checked += 1
        
        if matches > 0:
            match_ratio = matches / total_checked
            potential_prefixes_to_remove.append({
                'prefix': prefix,
                'matches': matches,
                'total_checked': total_checked,
                'match_ratio': match_ratio
            })
    
    # Sort by match ratio
    analysis['potential_prefix_mappings'] = {
        'add_to_local': sorted(potential_prefixes_to_add, key=lambda x: x['match_ratio'], reverse=True),
        'remove_from_qwen': sorted(potential_prefixes_to_remove, key=lambda x: x['match_ratio'], reverse=True)
    }
    
    # Find common suffixes (useful for debugging)
    local_suffixes = set()
    qwen_suffixes = set()
    
    for key in local_keys:
        parts = key.split('.')
        if len(parts) >= 2:
            local_suffixes.add('.'.join(parts[-2:]))  # Last two parts
    
    for key in qwen_keys:
        parts = key.split('.')
        if len(parts) >= 2:
            qwen_suffixes.add('.'.join(parts[-2:]))  # Last two parts
    
    analysis['common_suffixes'] = local_suffixes & qwen_suffixes
    
    return analysis


def compare_parameters(
    local_params: Dict[str, Tuple],
    target_params: Dict[str, Tuple],
    ignore_buffers: bool = True
) -> Tuple[Set[str], Set[str], Dict[str, Tuple], Dict[str, any]]:
    """
    Compare parameter dictionaries (key -> shape) with pattern analysis.
    
    Returns:
        missing_keys: Keys in target_params but not in local_params
        extra_keys: Keys in local_params but not in target_params
        shape_mismatches: Dict of key -> (local_shape, target_shape) for mismatched shapes
        pattern_analysis: Results from key pattern analysis
    """
    local_keys = set(local_params.keys())
    target_keys = set(target_params.keys())
    
    # Filter out known buffers if requested
    if ignore_buffers:
        # rotary_emb.inv_freq are buffers computed at runtime, not trainable parameters
        buffer_patterns = ["rotary_emb.inv_freq"]
        filtered_target_keys = set()
        for key in target_keys:
            is_buffer = any(pattern in key for pattern in buffer_patterns)
            if not is_buffer:
                filtered_target_keys.add(key)
        
        if len(filtered_target_keys) < len(target_keys):
            logger.info(f"Filtered out {len(target_keys) - len(filtered_target_keys)} buffer keys from target model")
        target_keys = filtered_target_keys
    
    missing_keys = target_keys - local_keys
    extra_keys = local_keys - target_keys
    common_keys = local_keys & target_keys
    
    shape_mismatches = {}
    for key in common_keys:
        local_shape = local_params[key]
        target_shape = target_params[key]
        if local_shape != target_shape:
            shape_mismatches[key] = (local_shape, target_shape)
    
    # Analyze key patterns for prefix/suffix differences
    pattern_analysis = analyze_key_patterns(local_keys, target_keys)
    
    return missing_keys, extra_keys, shape_mismatches, pattern_analysis


def print_comparison_results(
    missing_keys: Set[str],
    extra_keys: Set[str],
    shape_mismatches: Dict[str, Tuple],
    local_params: Dict[str, Tuple],
    target_params: Dict[str, Tuple],
    pattern_analysis: Dict[str, any]
):
    """Print detailed comparison results."""
    print("\n" + "="*80)
    print("CHECKPOINT PARAMETER COMPARISON RESULTS")
    print("="*80)
    
    print(f"\n📊 SUMMARY:")
    print(f"  Local checkpoint parameters: {len(local_params)}")
    print(f"  Target model parameters: {len(target_params)}")
    print(f"  Common parameters: {len(set(local_params.keys()) & set(target_params.keys()))}")
    
    # Check if keys are fully included
    print(f"\n🔑 KEY COVERAGE:")
    if not missing_keys:
        print("  ✅ All target model keys are present in local checkpoint")
    else:
        print(f"  ❌ Missing {len(missing_keys)} keys from target model")
        
    if not extra_keys:
        print("  ✅ No extra keys in local checkpoint")
    else:
        print(f"  ⚠️  Found {len(extra_keys)} extra keys in local checkpoint")
    
    # Check shape consistency
    print(f"\n📐 SHAPE CONSISTENCY:")
    if not shape_mismatches:
        print("  ✅ All parameter shapes match exactly")
    else:
        print(f"  ❌ Found {len(shape_mismatches)} shape mismatches")
    
    # Detailed missing keys
    if missing_keys:
        print(f"\n❌ MISSING KEYS ({len(missing_keys)}):")
        for i, key in enumerate(sorted(missing_keys)[:10], 1):
            print(f"  {i}. {key}")
        if len(missing_keys) > 10:
            print(f"  ... and {len(missing_keys) - 10} more")
    
    # Detailed extra keys
    if extra_keys:
        print(f"\n⚠️  EXTRA KEYS ({len(extra_keys)}):")
        for i, key in enumerate(sorted(extra_keys)[:10], 1):
            print(f"  {i}. {key}")
        if len(extra_keys) > 10:
            print(f"  ... and {len(extra_keys) - 10} more")
    
    # Detailed shape mismatches
    if shape_mismatches:
        print(f"\n❌ SHAPE MISMATCHES ({len(shape_mismatches)}):")
        for i, (key, (local_shape, target_shape)) in enumerate(list(shape_mismatches.items())[:10], 1):
            print(f"  {i}. {key}:")
            print(f"     Local: {local_shape}")
            print(f"     Target:  {target_shape}")
        if len(shape_mismatches) > 10:
            print(f"  ... and {len(shape_mismatches) - 10} more")
    
    # Pattern analysis section
    print(f"\n🔍 KEY PATTERN ANALYSIS:")
    
    # Show prefix analysis
    if pattern_analysis['potential_prefix_mappings']['add_to_local']:
        print(f"\n📝 POTENTIAL PREFIX TO ADD TO LOCAL KEYS:")
        for i, mapping in enumerate(pattern_analysis['potential_prefix_mappings']['add_to_local'][:3], 1):
            print(f"  {i}. Add prefix '{mapping['prefix']}' → {mapping['matches']}/{mapping['total_checked']} matches ({mapping['match_ratio']:.1%})")
            
            # Show examples
            if mapping['match_ratio'] > 0.1:  # If >10% match rate, show examples
                example_count = 0
                for local_key in sorted(local_params.keys())[:10]:
                    potential_target_key = f"{mapping['prefix']}.{local_key}"
                    if potential_target_key in target_params.keys() and example_count < 3:
                        print(f"     Example: {local_key} → {potential_target_key}")
                        example_count += 1
    
    if pattern_analysis['potential_prefix_mappings']['remove_from_qwen']:
        print(f"\n📝 POTENTIAL PREFIX TO REMOVE FROM TARGET KEYS:")
        for i, mapping in enumerate(pattern_analysis['potential_prefix_mappings']['remove_from_qwen'][:3], 1):
            print(f"  {i}. Remove prefix '{mapping['prefix']}' → {mapping['matches']}/{mapping['total_checked']} matches ({mapping['match_ratio']:.1%})")
            
            # Show examples
            if mapping['match_ratio'] > 0.1:  # If >10% match rate, show examples
                example_count = 0
                for target_key in sorted(target_params.keys())[:20]:
                    if target_key.startswith(f"{mapping['prefix']}."):
                        local_key = target_key[len(mapping['prefix'])+1:]
                        if local_key in local_params.keys() and example_count < 3:
                            print(f"     Example: {target_key} → {local_key}")
                            example_count += 1
    
    # Show common suffixes
    if pattern_analysis['common_suffixes']:
        print(f"\n🔗 COMMON KEY SUFFIXES ({len(pattern_analysis['common_suffixes'])} found):")
        for i, suffix in enumerate(sorted(pattern_analysis['common_suffixes'])[:5], 1):
            print(f"  {i}. ...{suffix}")
        if len(pattern_analysis['common_suffixes']) > 5:
            print(f"     ... and {len(pattern_analysis['common_suffixes']) - 5} more")
    
    # Show unique prefixes for debugging
    local_only_prefixes = pattern_analysis['local_prefixes'] - pattern_analysis['qwen_prefixes']
    qwen_only_prefixes = pattern_analysis['qwen_prefixes'] - pattern_analysis['local_prefixes']
    
    if local_only_prefixes:
        print(f"\n📋 LOCAL-ONLY PREFIXES ({len(local_only_prefixes)} found):")
        for i, prefix in enumerate(sorted(local_only_prefixes)[:5], 1):
            print(f"  {i}. {prefix}")
        if len(local_only_prefixes) > 5:
            print(f"     ... and {len(local_only_prefixes) - 5} more")
    
    if qwen_only_prefixes:
        print(f"\n📋 QWEN-ONLY PREFIXES ({len(qwen_only_prefixes)} found):")
        for i, prefix in enumerate(sorted(qwen_only_prefixes)[:5], 1):
            print(f"  {i}. {prefix}")
        if len(qwen_only_prefixes) > 5:
            print(f"     ... and {len(qwen_only_prefixes) - 5} more")

    # Final verdict
    print(f"\n{'='*80}")
    print("FINAL VERDICT:")
    if not missing_keys and not shape_mismatches:
        print("✅ PASS: Local checkpoint is fully compatible with target model")
    else:
        print("❌ FAIL: Local checkpoint has compatibility issues")
        if missing_keys:
            print(f"  - Missing {len(missing_keys)} required keys")
        if shape_mismatches:
            print(f"  - {len(shape_mismatches)} shape mismatches")
        
        # Suggest fix based on pattern analysis
        best_mapping = None
        if pattern_analysis['potential_prefix_mappings']['add_to_local']:
            best_mapping = pattern_analysis['potential_prefix_mappings']['add_to_local'][0]
            if best_mapping['match_ratio'] > 0.8:  # >80% match
                print(f"\n💡 SUGGESTED FIX:")
                print(f"   Try adding prefix '{best_mapping['prefix']}' to local checkpoint keys")
                print(f"   This would resolve ~{best_mapping['matches']} parameter mismatches")
        
        if pattern_analysis['potential_prefix_mappings']['remove_from_qwen']:
            remove_mapping = pattern_analysis['potential_prefix_mappings']['remove_from_qwen'][0]
            if remove_mapping['match_ratio'] > 0.8:  # >80% match
                if best_mapping is None or remove_mapping['match_ratio'] > best_mapping['match_ratio']:
                    print(f"\n💡 SUGGESTED FIX:")
                    print(f"   Try removing prefix '{remove_mapping['prefix']}' from vLLM model keys")
                    print(f"   This would resolve ~{remove_mapping['matches']} parameter mismatches")
    
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Compare local checkpoint with target model and calculate L2 distance")
    parser.add_argument(
        "checkpoint_path",
        type=str,
        help="Path to local checkpoint (model.pt file or HuggingFace model directory)"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Model name from HuggingFace or path"
    )
    parser.add_argument(
        "--model-type",
        choices=["qwen", "vllm"],
        default="qwen",
        help="Type of model to compare against: qwen (HuggingFace) or vllm"
    )
    parser.add_argument(
        "--save-report",
        type=str,
        help="Save comparison report to file"
    )
    parser.add_argument(
        "--transform-keys",
        choices=["none", "hf_to_vllm", "hf_to_qwen"],
        default="none",
        help="Transform checkpoint keys: none (default), hf_to_vllm (for vLLM models), hf_to_qwen (for Qwen models)"
    )
    parser.add_argument(
        "--ignore-buffers",
        action="store_true",
        help="Ignore non-trainable buffers like rotary_emb.inv_freq when comparing"
    )
    parser.add_argument(
        "--calculate-l2",
        action="store_true",
        help="Calculate L2 distance between checkpoints when fully compatible"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float16", "float32", "bfloat16"],
        help="Data type for L2 distance calculation (default: float32)"
    )
    parser.add_argument(
        "--test-vllm-load",
        action="store_true",
        help="Test vLLM load_weights function (debug mode for vllm_rollout_spmd.py)"
    )
    
    args = parser.parse_args()
    
    # If test-vllm-load is specified, run that test and exit
    if args.test_vllm_load:
        success = test_vllm_load_weights(args.checkpoint_path, args.model_name)
        return 0 if success else 1
    
    try:
        # Extract parameters from both sources
        logger.info("Starting parameter comparison...")
        # Load full tensors if L2 calculation is requested
        local_params = extract_checkpoint_parameters(args.checkpoint_path, load_full_tensors=args.calculate_l2)
        
        # Extract target model parameters based on type
        if args.model_type == "vllm":
            logger.info("Comparing against vLLM model structure...")
            target_params = extract_vllm_model_parameters(args.model_name, load_full_tensors=args.calculate_l2)
            # Auto-set transformation if not specified
            if args.transform_keys == "none":
                logger.info("Auto-setting transformation to hf_to_vllm for vLLM comparison")
                args.transform_keys = "hf_to_vllm"
        else:
            logger.info("Comparing against Qwen HuggingFace model...")
            target_params = extract_qwen_model_parameters(args.model_name, load_full_tensors=args.calculate_l2)
            # Auto-set transformation if not specified
            if args.transform_keys == "none" and args.model_type == "qwen":
                logger.info("Auto-setting transformation to hf_to_qwen for Qwen comparison")
                args.transform_keys = "hf_to_qwen"
        
        # Apply key transformation if requested
        if args.transform_keys != "none":
            logger.info(f"Applying {args.transform_keys} key transformation...")
            
            if args.calculate_l2:
                # When calculating L2, we have actual tensors
                # Apply transformation directly on the tensors (no weight fusion for vLLM)
                transformed_state = transform_checkpoint_keys(local_params, mode=args.transform_keys)
                local_params = transformed_state
            else:
                # When not calculating L2, we only have shapes
                # Create dummy state dict with ACTUAL SHAPES
                dummy_local_state = {}
                for key, shape in local_params.items():
                    # Create tensors with the actual shape (filled with zeros)
                    dummy_local_state[key] = torch.zeros(shape)
                
                # Apply transformation (no weight fusion for vLLM)
                transformed_state = transform_checkpoint_keys(dummy_local_state, mode=args.transform_keys)
                
                # Extract the transformed parameter shapes
                transformed_params = {}
                for key, tensor in transformed_state.items():
                    transformed_params[key] = tuple(tensor.shape)
                
                logger.info(f"Transformed {len(local_params)} keys -> {len(transformed_params)} keys")
                local_params = transformed_params
        
        # When calculating L2, extract shapes for comparison
        if args.calculate_l2:
            # Extract shapes from tensors for comparison
            local_shapes = {k: tuple(v.shape) if isinstance(v, torch.Tensor) else v for k, v in local_params.items()}
            target_shapes = {k: tuple(v.shape) if isinstance(v, torch.Tensor) else v for k, v in target_params.items()}
        else:
            local_shapes = local_params
            target_shapes = target_params
        
        # Compare parameters (using shapes)
        missing_keys, extra_keys, shape_mismatches, pattern_analysis = compare_parameters(
            local_shapes, target_shapes, ignore_buffers=args.ignore_buffers
        )
        
        # Print comparison results
        print_comparison_results(missing_keys, extra_keys, shape_mismatches, local_shapes, target_shapes, pattern_analysis)
        
        # Calculate L2 distance if requested and checkpoints are compatible
        if args.calculate_l2:
            if not missing_keys and not shape_mismatches:
                logger.info("\nCheckpoints are fully compatible. Calculating L2 distance...")
                
                # Import L2 calculation function
                from verl.utils.model_utils import calculate_state_dict_l2_distance
                
                # Convert dtype if needed
                dtype_map = {
                    "float16": torch.float16,
                    "float32": torch.float32,
                    "bfloat16": torch.bfloat16
                }
                target_dtype = dtype_map.get(args.dtype, torch.float32)
                
                # Convert tensors to target dtype
                local_tensors = {}
                target_tensors = {}
                
                for key in local_params.keys():
                    if key in target_params:
                        local_tensors[key] = local_params[key].to(target_dtype)
                        target_tensors[key] = target_params[key].to(target_dtype)
                
                # Calculate L2 distance
                l2_results = calculate_state_dict_l2_distance(local_tensors, target_tensors)
                
                # Print L2 distance results
                print("\n" + "="*80)
                print("L2 DISTANCE CALCULATION RESULTS")
                print("="*80)
                print(f"\n📏 Total L2 distance: {l2_results['total_distance']:.8f}")
                print(f"📊 Average L2 distance per parameter: {l2_results['avg_distance']:.8f}")
                print(f"🔢 Matched parameters: {l2_results['matched_params']}/{l2_results['dict1_params']}")
                
                # Show top parameters with largest L2 distance
                if 'per_param_distances' in l2_results:
                    sorted_params = sorted(l2_results['per_param_distances'].items(), 
                                         key=lambda x: x[1], reverse=True)
                    print(f"\n📈 Top 10 parameters with largest L2 distance:")
                    for i, (param_name, l2_dist) in enumerate(sorted_params[:10], 1):
                        print(f"  {i:2d}. {param_name}: {l2_dist:.6f}")
                    
                    # Show distribution statistics
                    distances = list(l2_results['per_param_distances'].values())
                    if distances:
                        import numpy as np
                        distances_array = np.array(distances)
                        print(f"\n📊 L2 Distance Statistics:")
                        print(f"  Min: {np.min(distances_array):.8f}")
                        print(f"  Max: {np.max(distances_array):.8f}")
                        print(f"  Mean: {np.mean(distances_array):.8f}")
                        print(f"  Median: {np.median(distances_array):.8f}")
                        print(f"  Std: {np.std(distances_array):.8f}")
                
                print("\n" + "="*80)
            else:
                logger.warning("\n⚠️  Cannot calculate L2 distance: checkpoints are not fully compatible")
                if missing_keys:
                    logger.warning(f"  Missing {len(missing_keys)} keys")
                if shape_mismatches:
                    logger.warning(f"  {len(shape_mismatches)} shape mismatches")
        
        # Save report if requested
        if args.save_report:
            with open(args.save_report, 'w') as f:
                f.write("CHECKPOINT PARAMETER COMPARISON REPORT\n")
                f.write("="*80 + "\n\n")
                f.write(f"Local checkpoint: {args.checkpoint_path}\n")
                f.write(f"Target model ({args.model_type}): {args.model_name}\n\n")
                f.write(f"Summary:\n")
                f.write(f"  Local parameters: {len(local_params)}\n")
                f.write(f"  Target parameters: {len(target_params)}\n")
                f.write(f"  Missing keys: {len(missing_keys)}\n")
                f.write(f"  Extra keys: {len(extra_keys)}\n")
                f.write(f"  Shape mismatches: {len(shape_mismatches)}\n\n")
                
                # Pattern analysis section
                f.write("Pattern Analysis:\n")
                if pattern_analysis['potential_prefix_mappings']['add_to_local']:
                    f.write("  Potential prefixes to add to local keys:\n")
                    for mapping in pattern_analysis['potential_prefix_mappings']['add_to_local'][:3]:
                        f.write(f"    - '{mapping['prefix']}': {mapping['matches']}/{mapping['total_checked']} matches ({mapping['match_ratio']:.1%})\n")
                
                if pattern_analysis['potential_prefix_mappings']['remove_from_qwen']:
                    f.write("  Potential prefixes to remove from qwen keys:\n")
                    for mapping in pattern_analysis['potential_prefix_mappings']['remove_from_qwen'][:3]:
                        f.write(f"    - '{mapping['prefix']}': {mapping['matches']}/{mapping['total_checked']} matches ({mapping['match_ratio']:.1%})\n")
                
                if pattern_analysis['common_suffixes']:
                    f.write(f"  Common suffixes ({len(pattern_analysis['common_suffixes'])}):\n")
                    for suffix in sorted(pattern_analysis['common_suffixes'])[:10]:
                        f.write(f"    - ...{suffix}\n")
                f.write("\n")
                
                if missing_keys:
                    f.write(f"Missing Keys:\n")
                    for key in sorted(missing_keys):
                        f.write(f"  - {key}: shape={target_params[key]}\n")
                    f.write("\n")
                
                if extra_keys:
                    f.write(f"Extra Keys:\n")
                    for key in sorted(extra_keys):
                        f.write(f"  - {key}: shape={local_params[key]}\n")
                    f.write("\n")
                
                if shape_mismatches:
                    f.write(f"Shape Mismatches:\n")
                    for key, (local_shape, qwen_shape) in sorted(shape_mismatches.items()):
                        f.write(f"  - {key}: local={local_shape}, qwen={qwen_shape}\n")
                
                # Add L2 distance results to report if calculated
                if args.calculate_l2 and 'l2_results' in locals():
                    f.write("\nL2 Distance Results:\n")
                    f.write(f"  Total L2 distance: {l2_results['total_distance']:.8f}\n")
                    f.write(f"  Average L2 per parameter: {l2_results['avg_distance']:.8f}\n")
                    f.write(f"  Matched parameters: {l2_results['matched_params']}\n")
            
            logger.info(f"Report saved to {args.save_report}")
        
        # Return exit code based on results
        if not missing_keys and not shape_mismatches:
            return 0
        else:
            return 1
            
    except Exception as e:
        logger.error(f"Error during comparison: {e}")
        import traceback
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    exit(main())