#!/usr/bin/env python3
"""
Test Step-GRPO advantage computation offline by loading response.pt
and reusing the trainer's flattening and advantage computation logic.

Usage:
    python test_step_grpo_offline.py --response_file /path/to/response.pt
"""

import argparse
import torch
import numpy as np
from pathlib import Path
from verl.protocol import DataProto
from verl.trainer.core_step_grpo import (
    compute_trace_advantage,
    compute_step_discounted_returns,
    compute_step_advantage,
    step_grpo_token_level_score_compute,
)
# Import flattening functions directly from trainer to ensure exact same logic
from verl.trainer.async_ray_trainer import AsyncRayPPOTrainer


def create_mock_trainer():
    """Create a minimal trainer instance with only the methods we need."""
    # We only need the instance methods for flattening, no full initialization
    class MockTrainer:
        def __init__(self):
            pass
        
        # Copy the flattening methods from AsyncRayPPOTrainer
        _flatten_stepwise_to_steps = AsyncRayPPOTrainer._flatten_stepwise_to_steps
        _left_pad_steps_to_batch = AsyncRayPPOTrainer._left_pad_steps_to_batch
    
    return MockTrainer()


def test_step_grpo_computation(response_file: str, gamma: float = 0.9, omega: float = 1.0):
    """Test Step-GRPO advantage computation offline."""
    print(f"\n{'='*80}")
    print(f"Loading response data from: {response_file}")
    print(f"{'='*80}\n")
    
    # Load DataProto
    batch = torch.load(response_file)
    print(f"Loaded batch with {len(batch)} traces")
    print(f"Keys in batch.batch: {list(batch.batch.keys()) if hasattr(batch, 'batch') else 'None'}")
    print(f"Keys in non_tensor_batch: {list(batch.non_tensor_batch.keys()) if hasattr(batch, 'non_tensor_batch') else 'None'}")
    
    # Extract trace rewards
    orig_trace_rewards = batch.batch.get("rewards")
    if orig_trace_rewards is None:
        print("ERROR: No rewards found in batch")
        return
    
    print(f"\nTrace rewards (FULL): {orig_trace_rewards.tolist()}")
    print(f"Reward stats: min={orig_trace_rewards.min():.4f}, max={orig_trace_rewards.max():.4f}, mean={orig_trace_rewards.mean():.4f}, std={orig_trace_rewards.std():.4f}")
    
    # Create mock trainer to access flattening methods
    trainer = create_mock_trainer()
    
    # Flatten stepwise to steps using trainer's methods
    # Force CPU for offline testing to avoid device mismatches
    print(f"\n{'='*80}")
    print("Step 1: Flattening stepwise data to flat steps (using trainer methods)")
    print(f"{'='*80}\n")
    
    steps, trace_index, step_index, step_length = trainer._flatten_stepwise_to_steps(batch)
    # Move to CPU for offline testing
    device = torch.device("cpu")
    trace_index = trace_index.to(device)
    step_index = step_index.to(device)
    step_length = step_length.to(device)
    
    print(f"Flattened to {len(steps)} total steps")
    print(f"trace_index (FULL): {trace_index.tolist()}")
    print(f"step_index (FULL): {step_index.tolist()}")
    print(f"step_length (FULL): {step_length.tolist()}")
    
    # Pad to batch using trainer's method
    pad_token_id = batch.meta_info.get("pad_token_id", 0)
    flat = trainer._left_pad_steps_to_batch(steps, pad_token_id=pad_token_id)
    
    # Ensure all flat batch tensors are on CPU
    # flat.batch is a TensorDict, so we need to use .keys() method
    for key in list(flat.batch.keys()):
        if isinstance(flat.batch[key], torch.Tensor):
            flat.batch[key] = flat.batch[key].to(device)
    
    flat.non_tensor_batch["trace_index"] = trace_index.detach().cpu().numpy()
    flat.non_tensor_batch["step_index"] = step_index.detach().cpu().numpy()
    flat.non_tensor_batch["step_length"] = step_length.detach().cpu().numpy()
    
    # Propagate trace-level task_id to step level (same logic as trainer)
    if "task_id" in batch.non_tensor_batch:
        tids = []
        for trace_idx in range(len(batch.non_tensor_batch["input_ids"])):
            n = len(batch.non_tensor_batch["input_ids"][trace_idx])
            tids.extend([batch.non_tensor_batch["task_id"][trace_idx]] * n)
        flat.non_tensor_batch["task_id"] = np.array(tids, dtype=object)
        print(f"Propagated task_id to {len(tids)} steps")
    else:
        print("WARNING: No task_id found in batch.non_tensor_batch")
    
    print(f"\nFlat batch shape: {flat.batch['input_ids'].shape}")
    print(f"response_mask shape: {flat.batch['response_mask'].shape}")
    print(f"All tensors on device: {device}")
    
    # Assign step rewards (only last step gets trace reward)
    print(f"\n{'='*80}")
    print("Step 2: Assigning step rewards (last step only)")
    print(f"{'='*80}\n")
    
    trace_rewards = orig_trace_rewards.to(device)
    num_steps = trace_index.shape[0]
    step_rewards = torch.zeros(num_steps, dtype=trace_rewards.dtype, device=device)
    
    unique_traj = torch.unique(trace_index)
    for traj_id in unique_traj:
        mask_traj = (trace_index == traj_id)
        steps_in_traj = step_index[mask_traj]
        max_step_idx = steps_in_traj.max()
        is_last_step = torch.logical_and(mask_traj, step_index == max_step_idx)
        step_rewards[is_last_step] = trace_rewards[traj_id]
    
    print(f"step_rewards (FULL): {step_rewards.tolist()}")
    nonzero_indices = torch.nonzero(step_rewards, as_tuple=False).squeeze()
    print(f"Non-zero rewards at {nonzero_indices.numel()} positions: {nonzero_indices.tolist() if nonzero_indices.numel() > 1 else [nonzero_indices.item()] if nonzero_indices.numel() == 1 else []}")
    if nonzero_indices.numel() > 0:
        print(f"Non-zero reward details:")
        for idx in (nonzero_indices if nonzero_indices.numel() <= 10 else nonzero_indices[:10]):
            idx_val = idx.item() if nonzero_indices.dim() > 0 else idx
            print(f"  Position {idx_val}: traj={trace_index[idx_val].item()}, step={step_index[idx_val].item()}, reward={step_rewards[idx_val].item()}")
    
    flat.batch["rewards"] = step_rewards
    
    # Compute trace advantages
    print(f"\n{'='*80}")
    print("Step 3: Computing trace-level advantages")
    print(f"{'='*80}\n")
    
    # Build group index from task_id
    trace_task_ids_arr = batch.non_tensor_batch.get("task_id", None)
    if trace_task_ids_arr is not None:
        trace_task_ids = trace_task_ids_arr.tolist() if hasattr(trace_task_ids_arr, "tolist") else list(trace_task_ids_arr)
    else:
        trace_task_ids = [None for _ in range(len(batch))]
    
    unique_ids = {}
    gid_list = []
    for tid in trace_task_ids:
        if tid not in unique_ids:
            unique_ids[tid] = len(unique_ids)
        gid_list.append(unique_ids[tid])
    group_index_trace = torch.tensor(gid_list, dtype=torch.long, device=device)
    
    print(f"Task IDs (FULL): {trace_task_ids}")
    print(f"Group indices (FULL): {group_index_trace.tolist()}")
    
    A_E_trace_scalar = compute_trace_advantage(
        trace_rewards=trace_rewards,
        group_index=group_index_trace,
    )
    
    print(f"\nTrace advantages (FULL): {A_E_trace_scalar.tolist()}")
    print(f"Trace adv stats: min={A_E_trace_scalar.min():.4f}, max={A_E_trace_scalar.max():.4f}, mean={A_E_trace_scalar.mean():.4f}, std={A_E_trace_scalar.std():.4f}")
    
    # Compute step returns
    print(f"\n{'='*80}")
    print(f"Step 4: Computing step discounted returns (gamma={gamma})")
    print(f"{'='*80}\n")
    
    step_returns = compute_step_discounted_returns(
        step_rewards=step_rewards,
        traj_index=trace_index,
        step_index=step_index,
        gamma=gamma,
    )
    
    print(f"\nstep_returns (FULL): {step_returns.tolist()}")
    print(f"Returns stats: min={step_returns.min():.4f}, max={step_returns.max():.4f}, mean={step_returns.mean():.4f}, std={step_returns.std():.4f}")
    
    # Compute step advantages
    print(f"\n{'='*80}")
    print("Step 5: Computing step-level advantages")
    print(f"{'='*80}\n")
    
    # Build step-level group index (task_id, step_index) pairs
    step_task_ids_arr = flat.non_tensor_batch.get("task_id", None)
    if step_task_ids_arr is not None:
        step_task_ids = step_task_ids_arr.tolist() if hasattr(step_task_ids_arr, "tolist") else list(step_task_ids_arr)
    else:
        step_task_ids = [None for _ in range(trace_index.shape[0])]
    
    print(f"Step-level task_ids (first 20): {step_task_ids[:20]}")
    print(f"Step-level task_ids unique count: {len(set(step_task_ids))}")
    
    pair_to_gid = {}
    gid_steps = []
    for tid, si in zip(step_task_ids, step_index.tolist()):
        key = (tid, int(si))
        if key not in pair_to_gid:
            pair_to_gid[key] = len(pair_to_gid)
        gid_steps.append(pair_to_gid[key])
    group_index_steps = torch.tensor(gid_steps, dtype=torch.long, device=device)
    
    print(f"Step group indices (FULL): {group_index_steps.tolist()}")
    print(f"Unique step groups (task_id, step_index): {len(pair_to_gid)}")
    print(f"Step group mapping (first 20): {dict(list(pair_to_gid.items())[:20])}")
    
    step_adv_token = compute_step_advantage(
        step_scores=step_returns,
        group_index=group_index_steps,
        response_mask=flat.batch["response_mask"],
    )
    
    # Compute episode advantages per step
    A_E_per_step = A_E_trace_scalar[trace_index]
    step_len_f = step_length.to(torch.float32).clamp_min(1.0)
    seqlen = flat.batch["response_mask"].shape[1]
    adv_episode_step = (A_E_per_step / step_len_f).unsqueeze(1).expand(-1, seqlen) * flat.batch["response_mask"]
    
    # Combine advantages
    print(f"\n{'='*80}")
    print(f"Step 6: Combining advantages (omega={omega})")
    print(f"{'='*80}\n")
    
    flat.batch["advantages"] = adv_episode_step + float(omega) * step_adv_token
    
    print(f"adv_episode_step (trace component):")
    print(f"  Shape: {adv_episode_step.shape}")
    print(f"  Stats: min={adv_episode_step.min():.4f}, max={adv_episode_step.max():.4f}, mean={adv_episode_step.mean():.4f}, std={adv_episode_step.std():.4f}")
    
    print(f"\nstep_adv_token (step component):")
    print(f"  Shape: {step_adv_token.shape}")
    print(f"  Stats: min={step_adv_token.min():.4f}, max={step_adv_token.max():.4f}, mean={step_adv_token.mean():.4f}, std={step_adv_token.std():.4f}")
    
    print(f"\nCombined advantages:")
    print(f"  Shape: {flat.batch['advantages'].shape}")
    print(f"  Stats: min={flat.batch['advantages'].min():.4f}, max={flat.batch['advantages'].max():.4f}, mean={flat.batch['advantages'].mean():.4f}, std={flat.batch['advantages'].std():.4f}")
    
    # Show per-step advantage statistics (valid tokens only)
    response_mask = flat.batch["response_mask"]
    valid_advantages = flat.batch["advantages"][response_mask > 0]
    print(f"\nValid token advantages (masked):")
    print(f"  Count: {valid_advantages.numel()}")
    print(f"  Stats: min={valid_advantages.min():.4f}, max={valid_advantages.max():.4f}, mean={valid_advantages.mean():.4f}, std={valid_advantages.std():.4f}")
    
    print(f"\n{'='*80}")
    print("Step-GRPO computation completed successfully!")
    print(f"{'='*80}\n")
    
    return flat


def main():
    parser = argparse.ArgumentParser(description="Test Step-GRPO advantage computation offline")
    parser.add_argument(
        "--response_file",
        type=str,
        default="../tmp/response.pt",
        help="Path to response.pt file containing rollout data"
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.95,
        help="Discount factor for step returns (default: 0.9)"
    )
    parser.add_argument(
        "--omega",
        type=float,
        default=1.0,
        help="Weight for step advantage component (default: 1.0)"
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.response_file).exists():
        print(f"ERROR: File not found: {args.response_file}")
        return
    
    # Run test
    test_step_grpo_computation(
        response_file=args.response_file,
        gamma=args.gamma,
        omega=args.omega
    )


if __name__ == "__main__":
    main()
