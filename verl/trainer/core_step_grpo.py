import torch
from typing import Tuple


def compute_trace_advantage(
    trace_rewards: torch.Tensor,
    group_index: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Episode-level (trace-level) advantage with mean AND std normalization per group.
    Matches GRPO logic: (score - mean) / (std + eps) per group.

    Args:
        trace_rewards: [B] scalar reward per trace
        group_index: [B] int64 grouping id (e.g., task_id)
        epsilon: numerical stability for std division

    Returns:
        advantages_episode_scalar: [B] scalar advantage per trace
    """
    assert trace_rewards.dim() == 1
    scores = trace_rewards
    device = trace_rewards.device
    
    # Build group mappings
    id2score = {}
    id2mean = {}
    id2std = {}
    
    bsz = scores.shape[0]
    for i in range(bsz):
        gid = group_index[i].item()
        if gid not in id2score:
            id2score[gid] = []
        id2score[gid].append(scores[i])
    
    print(f"  [compute_trace_advantage] Processing {len(id2score)} unique groups")
    for gid in id2score:
        group_scores = torch.stack(id2score[gid])
        assert len(group_scores) > 1, f"GRPO needs rollout.n > 1 per group, got {len(group_scores)} for group {gid}"
        mean_val = group_scores.mean()
        std_val = group_scores.std()
        id2mean[gid] = mean_val
        id2std[gid] = std_val
        print(f"    Group {gid}: n={len(group_scores)}, mean={mean_val.item():.4f}, std={std_val.item():.4f}")
    
    # Normalize: (score - mean) / (std + eps)
    normalized_scores = torch.zeros_like(scores)
    for i in range(bsz):
        gid = group_index[i].item()
        normalized_scores[i] = (scores[i] - id2mean[gid]) / (id2std[gid] + epsilon)
    
    print(f"  [compute_trace_advantage] Result advantages: min={normalized_scores.min().item():.4f}, max={normalized_scores.max().item():.4f}, mean={normalized_scores.mean().item():.4f}, std={normalized_scores.std().item():.4f}")
    return normalized_scores


def compute_step_discounted_returns(
    step_rewards: torch.Tensor,
    traj_index: torch.Tensor,
    step_index: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """
    Compute discounted returns per step within each trajectory.

    Args:
        step_rewards: [S]
        traj_index: [S] int64 trajectory id per step
        step_index: [S] int64 0-based order within trajectory
        gamma: discount factor

    Returns:
        step_returns: [S]
    """
    assert step_rewards.dim() == 1
    assert traj_index.shape == step_index.shape == step_rewards.shape

    device = step_rewards.device
    step_returns = torch.zeros_like(step_rewards, device=device, dtype=step_rewards.dtype)

    print(f"\n[compute_step_discounted_returns] gamma={gamma}")
    unique_traj = torch.unique(traj_index)
    for t in unique_traj[:3]:  # Debug first 3 trajectories
        mask_t = (traj_index == t)
        if not torch.any(mask_t):
            continue
        # Order steps within this trajectory by step_index
        idx_t = torch.nonzero(mask_t, as_tuple=False).squeeze(1)
        order = torch.argsort(step_index[idx_t])
        ordered_idx = idx_t[order]

        rewards_t = step_rewards[ordered_idx]
        print(f"  Traj {t.item()}: {rewards_t.numel()} steps, rewards={rewards_t.tolist()}")
        
        returns_t = torch.zeros_like(rewards_t)
        running = torch.tensor(0.0, device=device, dtype=rewards_t.dtype)
        for i in range(rewards_t.numel() - 1, -1, -1):
            running = rewards_t[i] + gamma * running
            returns_t[i] = running

        print(f"  Traj {t.item()}: returns={returns_t.tolist()}")
        
        # Scatter back to original step positions
        step_returns[ordered_idx] = returns_t

    # Process remaining trajectories without logging
    for t in unique_traj[3:]:
        mask_t = (traj_index == t)
        if not torch.any(mask_t):
            continue
        idx_t = torch.nonzero(mask_t, as_tuple=False).squeeze(1)
        order = torch.argsort(step_index[idx_t])
        ordered_idx = idx_t[order]

        rewards_t = step_rewards[ordered_idx]
        returns_t = torch.zeros_like(rewards_t)
        running = torch.tensor(0.0, device=device, dtype=rewards_t.dtype)
        for i in range(rewards_t.numel() - 1, -1, -1):
            running = rewards_t[i] + gamma * running
            returns_t[i] = running

        step_returns[ordered_idx] = returns_t

    return step_returns


def compute_step_advantage(
    step_scores: torch.Tensor,
    group_index: torch.Tensor,
    response_mask: torch.Tensor,
    epsilon: float = 1e-6,
    remove_std: bool = True,
) -> torch.Tensor:
    """
    Compute step-level advantages with mean/std normalization per group, then
    broadcast to token level using response_mask.

    Args:
        step_scores: [S]
        group_index: [S] int64 grouping id (e.g., uid or traj_index)
        response_mask: [S, L]

    Returns:
        step_advantages_token_level: [S, L]
    """
    assert step_scores.dim() == 1
    assert group_index.dim() == 1 and group_index.shape[0] == step_scores.shape[0]
    assert response_mask.dim() == 2 and response_mask.shape[0] == step_scores.shape[0]

    device = step_scores.device

    # Per-group normalization with gating: use std only if group size > 4 and std > 0
    adv_per_step = torch.zeros_like(step_scores, device=device)
    unique_groups = torch.unique(group_index)
    for g in unique_groups:
        mask_g = (group_index == g)
        if not torch.any(mask_g):
            continue
        idx = torch.nonzero(mask_g, as_tuple=False).squeeze(1)
        vals = step_scores[idx]
        K = int(vals.numel())
        mu = vals.mean()
        if remove_std:
            # Match async trainer: denom = std if (K>4 and std>0) else 1
            std = vals.std(unbiased=False)
            use_std = (K > 4) and (std.item() > 0.0)
            denom = std if use_std else torch.tensor(1.0, device=device, dtype=vals.dtype)
            norm_vals = (vals - mu) / denom
        else:
            norm_vals = (vals - mu) / vals.std(unbiased=False).clamp_min(epsilon)
        adv_per_step[idx] = norm_vals
    
    print(f"adv_per_step {adv_per_step}")
    # Broadcast to tokens WITHOUT dividing by step length (each token contributes to step advantage)
    adv_token = adv_per_step.unsqueeze(1).expand(-1, response_mask.shape[1]) * response_mask
    return adv_token



def step_grpo_token_level_score_compute(
    traj_index: torch.Tensor,
    step_index: torch.Tensor,
    step_length: torch.Tensor,
    response_mask: torch.Tensor,
    trace_rewards: torch.Tensor,
    success_threshold: float = 0.0,
) -> torch.Tensor:
    """
    Compute token-level scores for step-GRPO: assign reward only to the last valid token
    of the last step in each trace if the trace succeeds; otherwise zeros.

    Args:
        traj_index: [S] int64 trajectory id per step
        step_index: [S] int64 step order within trajectory
        step_length: [S] int64 valid token count per step
        response_mask: [S, L] float tensor with 1 for valid tokens
        trace_rewards: [T] float tensor of per-trace rewards (T = num_traces)
        success_threshold: threshold above which a trace is considered success

    Returns:
        token_scores: [S, L] float tensor
    """
    assert traj_index.dim() == 1 and step_index.dim() == 1 and step_length.dim() == 1
    assert response_mask.dim() == 2
    device = response_mask.device
    S, L = response_mask.shape
    token_scores = torch.zeros((S, L), dtype=torch.float32, device=device)

    if traj_index.numel() == 0:
        return token_scores

    num_traces = int(traj_index.max().item()) + 1

    for t in range(num_traces):
        rows = torch.nonzero(traj_index == t, as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            continue
        # last step in this trajectory
        last_row_rel = torch.argmax(step_index[rows])
        r = rows[last_row_rel].item()
        reward_t = trace_rewards[t]
        if float(reward_t.item()) > success_threshold:
            valid_len = int(response_mask[r].sum().item())
            if valid_len > 0:
                token_scores[r, valid_len - 1] = reward_t

    return token_scores
