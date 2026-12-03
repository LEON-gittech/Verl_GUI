# Copyright 2022 The HuggingFace Team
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
Core functions to implement PPO algorithms.
The function implemented in this file should be used by trainer with different distributed strategies to
implement PPO
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..utils import torch_functional as VF

def agg_loss(loss_mat: torch.Tensor, loss_mask: torch.Tensor, reduction: str) -> torch.Tensor:
    """
    Aggregate a per-token loss matrix into a scalar loss.

    Args:
        loss_mat: (bs, response_length)
        loss_mask: (bs, response_length)
        reduction: one of
            - "token-mean": masked mean over all tokens
            - "seq-mean-token-sum": per-seq token-sum then mean across sequences
            - "seq-mean-token-mean": per-seq masked mean then mean across sequences
            - "seq-mean-token-sum-norm": total token-sum divided by response_length (static divisor)
            - "grpo": alias of "seq-mean-token-mean"
            - "step_grpo": alias of "token-mean"

    Returns:
        Scalar torch.Tensor
    """
    if reduction == "token-mean":
        return VF.masked_mean(loss_mat, loss_mask)
    elif reduction == "seq-mean-token-sum":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        return torch.mean(seq_losses)
    elif reduction == "seq-mean-token-mean":
        denom = torch.clamp(torch.sum(loss_mask, dim=-1), min=1.0)
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / denom
        return torch.mean(seq_losses)
    elif reduction == "seq-mean-token-sum-norm":
        seq_losses = torch.sum(loss_mat * loss_mask, dim=-1)
        return torch.sum(seq_losses) / loss_mask.shape[-1]
    else:
        raise ValueError(f"Invalid reduction: {reduction}")


if TYPE_CHECKING:
    from .config import AlgorithmConfig


class KLController(ABC):
    kl_coef: float
    """KL coefficient."""

    @abstractmethod
    def update(self, current_kl: float, n_steps: int) -> None:
        """Update kl_coef according to current KL."""
        ...


class AdaptiveKLController(KLController):
    """Adaptive KL controller described in: https://arxiv.org/pdf/1909.08593.pdf

    Copied from https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/utils.py#L54"""

    def __init__(self, init_kl_coef: float, target_kl: float, horizon: float):
        self.kl_coef = init_kl_coef
        self.target = target_kl
        self.horizon = horizon

    def update(self, current_kl: float, n_steps: int) -> None:
        target = self.target
        proportional_error = np.clip(current_kl / target - 1, -0.2, 0.2)
        mult = 1 + proportional_error * n_steps / self.horizon
        self.kl_coef *= mult


class FixedKLController(KLController):
    """Fixed KL controller.

    Copeid from https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/utils.py#L72"""

    def __init__(self, init_kl_coef: float):
        self.kl_coef = init_kl_coef

    def update(self, current_kl: float, n_steps: int) -> None:
        pass


def get_kl_controller(algorithm_config: "AlgorithmConfig") -> KLController:
    """Adapted from https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L319"""
    if algorithm_config.kl_type == "fixed":
        kl_ctrl = FixedKLController(init_kl_coef=algorithm_config.kl_coef)
    elif algorithm_config.kl_type == "adaptive":
        assert algorithm_config.kl_horizon > 0, f"horizon must be larger than 0. Got {algorithm_config.kl_horizon}."
        kl_ctrl = AdaptiveKLController(
            init_kl_coef=algorithm_config.kl_coef,
            target_kl=algorithm_config.kl_target,
            horizon=algorithm_config.kl_horizon,
        )
    else:
        raise ValueError(f"Unknown kl type: {algorithm_config.kl_type}.")

    return kl_ctrl


@torch.no_grad()
def compute_gae_advantage_return(
    token_level_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: torch.Tensor,
    lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Adapted from https://github.com/huggingface/trl/blob/v0.16.0/trl/trainer/ppo_trainer.py#L513

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        values: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length). The token after eos tokens have mask zero.
        gamma: `(float)`
            discounted factor used in RL
        lam: `(float)`
            lambda value when computing Generalized Advantage Estimation (https://arxiv.org/abs/1506.02438)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    lastgaelam = 0
    advantages_reversed = []
    gen_len = token_level_rewards.shape[-1]
    for t in reversed(range(gen_len)):
        nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
        delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lam * lastgaelam
        advantages_reversed.append(lastgaelam)

    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    returns = advantages + values
    advantages = VF.masked_whiten(advantages, response_mask)
    return advantages, returns


# NOTE(sgm): this implementation only consider outcome supervision, where the reward is a scalar.
@torch.no_grad()
def compute_grpo_trace_advantage(
    rewards: torch.Tensor, task_index, eps: float = 1e-6
) -> torch.Tensor:
    """
    Compute trace-level (scalar) GRPO advantages without token broadcasting.

    This function normalizes rewards per task group and returns scalar advantages.
    Token-level broadcasting is done separately in the worker.

    Args:
        rewards: Scalar rewards per sample, shape: (batch_size,)
        task_index: Task IDs for grouping (list/array of task identifiers)
        eps: Small epsilon for numerical stability

    Returns:
        advantages: Scalar advantages per sample, shape: (batch_size,)
    """
    id2score = defaultdict(list)
    id2mean, id2std = {}, {}

    batch_size = rewards.shape[0]

    # Group rewards by task_id
    for i in range(batch_size):
        id2score[task_index[i]].append(rewards[i])

    # Compute mean and std for each task group
    for task_id in id2score:
        task_rewards = torch.stack(id2score[task_id])
        id2mean[task_id] = task_rewards.mean()
        id2std[task_id] = task_rewards.std()

    # Normalize within each group
    advantages = torch.zeros_like(rewards)
    for i in range(batch_size):
        task_id = task_index[i]
        advantages[i] = (rewards[i] - id2mean[task_id]) / (id2std[task_id] + eps)

    return advantages


@torch.no_grad()
def compute_grpo_outcome_advantage(
    token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for GRPO, operating only on Outcome reward
    (with only one scalar reward for each response).

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    scores = token_level_rewards.sum(dim=-1)
    id2score = defaultdict(list)
    id2mean, id2std = {}, {}

    bsz = scores.shape[0]
    for i in range(bsz):
        id2score[index[i]].append(scores[i])

    for idx in id2score:
        assert len(id2score[idx]) > 1, "GRPO needs rollout.n > 1."
        id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
        id2std[idx] = torch.std(torch.tensor(id2score[idx]))

    for i in range(bsz):
        scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + eps)

    returns = scores.unsqueeze(-1) * response_mask
    return returns, returns


@torch.no_grad()
def compute_rloo_outcome_advantage(
    token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for RLOO based on https://arxiv.org/abs/2402.14740

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2sum = {}
    bsz = scores.shape[0]
    for i in range(bsz):
        id2score[index[i]].append(scores[i])

    for idx in id2score:
        id2sum[idx] = torch.sum(torch.tensor(id2score[idx]))

    for i in range(bsz):
        sample_num = len(id2score[index[i]])
        assert sample_num > 1, "RLOO needs rollout.n > 1."
        baseline = (id2sum[index[i]] - scores[i]) / (sample_num - 1)
        scores[i] = scores[i] - baseline

    returns = scores.unsqueeze(-1) * response_mask
    return returns, returns


@torch.no_grad()
def compute_reinforce_plus_plus_outcome_advantage(
    token_level_rewards: torch.Tensor, response_mask: torch.Tensor, gamma: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for REINFORCE++.
    This implementation is based on the paper: https://arxiv.org/abs/2501.03262

    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    returns = torch.zeros_like(token_level_rewards)
    running_return = 0
    for t in reversed(range(token_level_rewards.shape[1])):
        running_return = token_level_rewards[:, t] + gamma * running_return
        returns[:, t] = running_return
        # Reset after EOS
        running_return = running_return * response_mask[:, t]

    advantages = VF.masked_whiten(returns, response_mask)
    return advantages, returns


@torch.no_grad()
def compute_remax_outcome_advantage(
    token_level_rewards: torch.Tensor, reward_baselines: torch.Tensor, response_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for ReMax, operating only on Outcome reward
    This implementation is based on the paper: https://arxiv.org/abs/2310.10505

    (with only one scalar reward for each response).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        reward_baselines: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)

    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        returns: `(torch.Tensor)`
            shape: (bs, response_length)

    """
    scores = token_level_rewards.sum(dim=-1) - reward_baselines
    returns = scores.unsqueeze(-1) * response_mask
    return returns, returns


def compute_rewards(
    token_level_scores: torch.Tensor,
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    kl_ratio: float,
) -> torch.Tensor:
    kl = log_probs - ref_log_probs
    return token_level_scores - kl * kl_ratio


def compute_policy_loss(
    old_log_probs: torch.Tensor,
    log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
    clip_ratio_dual: float,
    reduction: str = "token",
    group_index=None,
    off_policy_mask: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the policy loss.

    Adapted from https://github.com/huggingface/trl/blob/v0.15.0/trl/trainer/ppo_trainer.py#L568

    Args:
        old_log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        log_prob: `(torch.Tensor)`
            shape: (bs, response_length)
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        clip_ratio_low: (float)
            The lower clip range used in PPO. See https://arxiv.org/abs/1707.06347
        clip_ratio_high: (float)
            The higher clip range used in DAPO. See https://arxiv.org/pdf/2503.14476
        clip_ratio_dual: (float)
            The dual clip range used in Dual-clip PPO. See https://arxiv.org/pdf/1912.09729
        off_policy_mask: `(torch.Tensor)` or None
            shape: (bs, response_length). Boolean mask where True indicates off-policy samples.
            For LUFFY mode: off-policy samples skip PPO clipping (use unclipped ratio directly).
            This aligns with LUFFY paper which states to "omit clip for off-policy rollouts"
            since the importance weight is naturally bounded by policy shaping f(x)=x/(x+γ).

    Returns:
        pg_loss: `a scalar torch.Tensor`
            policy gradient loss computed via PPO
        pg_clipfrac_higher: (float)
            a float number indicating the fraction of policy gradient loss being clipped to a higher value
        pg_clipfrac_lower: (float)
            a float number indicating the fraction of policy gradient loss being clipped to a lower value
        ppo_kl: (float)
            a float number indicating the mean KL divergence between the old policy and the new policy

    """
    negative_approx_kl = log_probs - old_log_probs
    # clamp the ratio before exp to avoid nan
    # see: https://github.com/pytorch/pytorch/issues/10729
    ratio = torch.exp(negative_approx_kl)
    clipped_ratio = torch.exp(
        torch.clamp(negative_approx_kl, np.log(1.0 - clip_ratio_low), np.log(1.0 + clip_ratio_high))
    )

    pg_loss = -advantages * ratio
    pg_loss2 = -advantages * clipped_ratio
    pg_loss3 = -advantages * clip_ratio_dual

    clipped_pg_loss_higher = torch.max(pg_loss, pg_loss2)  # clip if pg_loss < pg_loss2
    pg_clipfrac_higher = (pg_loss < pg_loss2).float()
    clipped_pg_loss_lower = torch.min(clipped_pg_loss_higher, pg_loss3)  # clip if pg_loss > pg_loss3 and adv < 0
    final_pg_loss = torch.where(advantages < 0, clipped_pg_loss_lower, clipped_pg_loss_higher)
    pg_clipfrac_lower = (clipped_pg_loss_higher > pg_loss3).float() * (advantages < 0).float()

    # LUFFY: For off-policy samples, use unclipped ratio (skip PPO clipping)
    # This aligns with LUFFY paper: "omit clip for off-policy rollouts" since
    # importance weight is naturally bounded by policy shaping f(x)=x/(x+γ) ∈ [0, 1/(1+γ)]
    if off_policy_mask is not None:
        # off_policy_mask: True = off-policy (use unclipped), False = on-policy (use clipped)
        final_pg_loss = torch.where(off_policy_mask, pg_loss, final_pg_loss)
        # Mark off-policy samples as not clipped for metrics
        pg_clipfrac_higher = torch.where(off_policy_mask, torch.zeros_like(pg_clipfrac_higher), pg_clipfrac_higher)
        pg_clipfrac_lower = torch.where(off_policy_mask, torch.zeros_like(pg_clipfrac_lower), pg_clipfrac_lower)

    # Reduction strategy
    # token / sequence handled by aggregator; group handled explicitly
    if reduction in ("token", "sequence", "token-mean", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"):
        reduction_map = {
            "token": "token-mean",
            "sequence": "seq-mean-token-mean",
        }
        agg_mode = reduction_map.get(reduction, reduction)
        final_pg_loss = agg_loss(final_pg_loss, response_mask, agg_mode)
    elif reduction == "group":
        per_sample_loss = VF.masked_mean(final_pg_loss, response_mask, dim=1)  # shape: (bs,)
        # Build group means using provided group_index (list/ndarray of group ids)
        if group_index is None:
            raise ValueError("group reduction requires `group_index`. Got None.")
        # Convert to list for iteration while keeping torch tensors for values
        try:
            group_index_list = list(group_index)
        except Exception as e:
            raise ValueError(f"Unable to iterate over group_index of type {type(group_index)}: {e}")

        group2vals = defaultdict(list)
        for i, gid in enumerate(group_index_list):
            group2vals[str(gid)].append(per_sample_loss[i])

        if len(group2vals) == 0:
            raise ValueError("Empty groups detected when performing group reduction.")

        group_means = torch.stack([torch.mean(torch.stack(v)) for v in group2vals.values()])
        final_pg_loss = group_means.mean()
    else:
        raise ValueError(f"Unknown reduction type: {reduction}.")

    pg_clipfrac_higher = VF.masked_mean(pg_clipfrac_higher, response_mask)
    pg_clipfrac_lower = VF.masked_mean(pg_clipfrac_lower, response_mask)
    ppo_kl = VF.masked_mean(-negative_approx_kl, response_mask)
    return final_pg_loss, pg_clipfrac_higher, pg_clipfrac_lower, ppo_kl


def compute_value_loss(
    vpreds: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
    action_mask: torch.Tensor,
    cliprange_value: float,
) -> Tuple[torch.Tensor, float]:
    """Compute the value loss.

    Adapted from https://github.com/huggingface/trl/blob/v0.15.0/trl/trainer/ppo_trainer.py#L556

    Args:
        vpreds (`torch.FloatTensor`):
            Predicted values of the value head, shape (`batch_size`, `response_length`)
        returns: (`torch.FloatTensor`):
            Ground truth returns, shape (`batch_size`, `response_length`)
        values (`torch.FloatTensor`):
            Old values of value head, shape (`batch_size`, `response_length`)
        action_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        cliprange_value: (float)
            The clip range for value net used in PPO. See https://arxiv.org/abs/1707.06347

    Returns:
        vf_loss: a scalar (`torch.FloatTensor`):
            value function loss
        vf_clipfrac: a float
            The ratio of vf being clipped

    """
    vpredclipped = torch.clamp(vpreds, values - cliprange_value, values + cliprange_value)
    vf_loss1 = torch.square(vpreds - returns)
    vf_loss2 = torch.square(vpredclipped - returns)
    vf_loss = 0.5 * VF.masked_mean(torch.max(vf_loss1, vf_loss2), action_mask)  # clip if vf_loss1 < vf_loss2
    vf_clipfrac = VF.masked_mean((vf_loss1 < vf_loss2).float(), action_mask)
    return vf_loss, vf_clipfrac


def kl_penalty_forward(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty: str) -> torch.FloatTensor:
    """Compute KL divergence forward value (for display).

    This function computes the KL divergence estimate that will be used as the
    forward value (what gets displayed in metrics). When using the gradient trick
    (kl_penalty ending with '+'), this value is detached and a different estimator
    is used for gradients.

    Adapted from https://github.com/huggingface/trl/blob/v0.11.0/trl/trainer/ppo_trainer.py#L1150
    See more description in http://joschu.net/blog/kl-approx.html

    Args:
        logprob: Log-probabilities of actions under current policy
        ref_logprob: Log-probabilities of actions under reference policy
        kl_penalty: Type of KL estimator (k1, k2, k3, low_var_kl, etc.)

    Returns:
        kl_estimate: KL divergence estimate
    """
    logprob, ref_logprob = logprob.float(), ref_logprob.float()

    # k1: Simple log-ratio (unbiased value, biased gradient)
    if kl_penalty in ("kl", "k1", "k1+"):
        return logprob - ref_logprob

    # k2: MSE (biased value, unbiased gradient)
    if kl_penalty in ("mse", "k2"):
        return 0.5 * (logprob - ref_logprob).square()

    if kl_penalty == "abs":
        return (logprob - ref_logprob).abs()

    # k3: Low-variance KL (unbiased value, biased gradient)
    # J. Schulman. Approximating kl divergence, 2020.
    # URL http://joschu.net/blog/kl-approx.html
    if kl_penalty in ("low_var_kl", "k3", "k3+", "low_var_kl+"):
        kl = ref_logprob - logprob
        # For numerical stability - CRITICAL: clamp BEFORE exp()
        kl = torch.clamp(kl, min=-20, max=20)
        ratio = torch.exp(kl)
        kld = (ratio - kl - 1).contiguous()
        return torch.clamp(kld, min=-10, max=10)

    # Full KL (requires full distribution)
    if kl_penalty == "full":
        return F.kl_div(ref_logprob, logprob, log_target=True, reduction="none").sum(-1)

    raise NotImplementedError(f"Unknown KL penalty: {kl_penalty}.")


def kl_penalty(logprob: torch.FloatTensor, ref_logprob: torch.FloatTensor, kl_penalty: str) -> torch.FloatTensor:
    """Compute KL divergence with optional straight-through gradient trick.

    The expectation of k1 and k3 estimator is the expected value of KL, but the
    expected gradient of k1 and k3 estimator is not the expected gradient of KL.
    On the other hand k2 estimator gives right gradient estimator, so we use a
    straight-through trick here if the kl_penalty method ends with '+', e.g., k3+.

    This allows us to get:
    - Forward pass: Accurate KL value (k1 or k3)
    - Backward pass: Unbiased gradients (k2)

    See more description in http://joschu.net/blog/kl-approx.html

    Args:
        logprob: Log-probabilities of actions under current policy
        ref_logprob: Log-probabilities of actions under reference policy
        kl_penalty: Type of KL estimator. Append '+' for gradient trick (e.g., 'k3+', 'low_var_kl+')

    Returns:
        kl_estimate: KL divergence (forward: k1/k3 value, backward: k2 gradient if using '+')
    """
    forward_score = kl_penalty_forward(logprob, ref_logprob, kl_penalty)

    # Regular mode: return forward value as-is
    if not kl_penalty.endswith("+") or kl_penalty in ("mse", "k2"):
        return forward_score

    # Straight-through gradient trick mode (k1+ or k3+):
    # Use k2 for backward gradient while keeping k1/k3 for forward value
    backward_score = 0.5 * (logprob - ref_logprob).square()

    # Magic: forward = k1/k3, backward = k2
    # forward: backward - backward + forward = forward (detach() removes from computation graph for values)
    # backward: only backward has gradients (forward.detach() is constant)
    return backward_score - backward_score.detach() + forward_score.detach()


# Backward compatibility alias
def compute_kl(log_probs: torch.FloatTensor, ref_log_probs: torch.FloatTensor, kl_penalty_type: str) -> torch.Tensor:
    """Backward compatibility wrapper for kl_penalty function.

    This function is kept for backward compatibility with existing code that uses
    compute_kl. New code should use kl_penalty directly.

    Args:
        log_probs: Log-probabilities of actions under current policy
        ref_log_probs: Log-probabilities of actions under reference policy
        kl_penalty_type: Type of KL estimator

    Returns:
        kl_estimate: KL divergence estimate
    """
    return kl_penalty(log_probs, ref_log_probs, kl_penalty_type)


def compute_sft_loss(
    log_probs: torch.Tensor,
    loss_mask: torch.Tensor,
    reduction: str = "mean"
) -> Tuple[torch.Tensor, dict]:
    """
    Compute SFT (Supervised Fine-Tuning) loss from model's log probabilities.

    This simplified implementation matches latest verl's losses.py:27-49 approach:
    - Uses log_probs directly (no manual logit computation)
    - Simple masked mean (no complex normalization)
    - loss_mask indicates which tokens to include (1=train, 0=ignore)

    **Alignment with latest verl:**
    - Removes 95th percentile normalization (more deterministic)
    - Uses standard masked_mean for reduction (cleaner, proven approach)
    - Compatible with optimized log_prob computation (Flash-Attention kernels)

    Args:
        log_probs: Per-token log probabilities from model
            shape: (batch_size, seq_len)
            These are log P(token[i+1] | context[:i+1]) for each position i
        loss_mask: Binary mask indicating which tokens to train on
            shape: (batch_size, seq_len)
            1 for response tokens (compute loss), 0 for prompt tokens (ignore)
        reduction: Loss reduction method ("mean" or "sum")

    Returns:
        sft_loss: Scalar tensor with the computed loss
        metrics: Dictionary with additional metrics:
            - "sft_num_valid_tokens": Number of response tokens
            - "sft_perplexity": exp(loss) for perplexity tracking

    Example:
        >>> # Model forward pass with log_prob computation
        >>> log_probs = model.compute_log_probs(input_ids, labels)  # (bs, seq_len)
        >>> loss_mask = create_loss_mask(prompt_length, response_length)  # (bs, seq_len)
        >>> loss, metrics = compute_sft_loss(log_probs, loss_mask)

    Note:
        This function expects log_probs to already be computed by the model or using
        verl.utils.torch_functional.logprobs_from_logits(). The log_probs should be
        aligned with the loss_mask (both have the same shape and correspond to the
        same token positions).
    """
    # DEBUG: Log input shapes
    print(f"[compute_sft_loss] Input shapes: log_probs={log_probs.shape}, loss_mask={loss_mask.shape}")

    # Simple masked mean (matches latest verl's implementation)
    # loss = -mean(log_probs * mask) over valid tokens
    loss = -VF.masked_mean(log_probs, loss_mask)
    print(f"[compute_sft_loss] Computed loss={loss.item():.6f}")

    # Compute auxiliary metrics for monitoring
    with torch.no_grad():
        num_valid_tokens = loss_mask.sum().item()

        # Perplexity: exp(loss)
        if num_valid_tokens > 0:
            perplexity = torch.exp(loss).item()
        else:
            perplexity = 0.0

        metrics = {
            "sft_num_valid_tokens": num_valid_tokens,
            "sft_perplexity": perplexity,
        }

    return loss, metrics
