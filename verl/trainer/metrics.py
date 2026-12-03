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

from typing import Any, Dict, List
import logging

import numpy as np
import torch

from ..protocol import DataProto


def reduce_metrics(metrics: Dict[str, List[Any]]) -> Dict[str, Any]:
    """
    Reduce metrics across workers/micro-batches.

    Special handling:
    - grad_norm: Use last value only (final accumulated gradient norm)
    - Tensor keys (_*_tensor): Skip reduction (handled separately by trainer)
    - Others: Mean (already properly weighted in compute_step_grpo_metrics)
    """
    reduced = {}
    for key, values in metrics.items():
        # Skip tensor keys - they should be extracted by trainer before calling reduce_metrics
        if key.startswith("_") and key.endswith("_tensor"):
            logging.warning(
                f"[reduce_metrics] Skipping tensor key '{key}' - should have been extracted by trainer!"
            )
            continue
        elif key.endswith("actor/grad_norm") or key.endswith("critic/grad_norm"):
            # Use last gradient norm (from final epoch, not averaged)
            reduced[key] = float(values[-1])
        else:
            # Standard averaging
            reduced[key] = np.mean(values)
    return reduced


def compute_data_metrics(batch: DataProto, use_critic: bool = False, adv_estimator: str = None) -> Dict[str, Any]:
    sequence_score = batch.batch["token_level_scores"].sum(-1)
    sequence_reward = batch.batch["token_level_rewards"].sum(-1)

    advantages = batch.batch["advantages"]
    returns = batch.batch["returns"]

    max_response_length = batch.batch["responses"].size(-1)

    # prompt_mask = batch.batch["attention_mask"][:, :-max_response_length].bool()
    # response_mask = batch.batch["attention_mask"][:, -max_response_length:].bool()
    prompt_mask = (torch.logical_and(batch.batch["attention_mask"], batch.batch["labels"] == -100)).bool()
    response_mask = (batch.batch["labels"] != -100).bool()

    max_prompt_length = prompt_mask.size(-1)
    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()
    num_images = (batch.batch["input_ids"] == 151655).bool().sum(-1).float() 
    response_length = response_length / num_images # average response length per action

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch["values"]
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    # Determine metric prefix based on specific advantage estimator
    if adv_estimator == "gae":
        prefix = "critic"  # GAE uses critic/value function
    elif adv_estimator == "grpo" or adv_estimator == "step_grpo":
        prefix = "grpo"    # GRPO-specific metrics
    elif adv_estimator == "reinforce_plus_plus":
        prefix = "reinforce"
    elif adv_estimator == "remax":
        prefix = "remax"
    else:
        # Fallback: use critic prefix if critic is used, otherwise algorithm
        prefix = "critic" if use_critic else "algorithm"

    metrics = {
        # score
        f"{prefix}/score/mean": torch.mean(sequence_score).detach().item(),
        f"{prefix}/score/max": torch.max(sequence_score).detach().item(),
        f"{prefix}/score/min": torch.min(sequence_score).detach().item(),
        # reward
        f"{prefix}/rewards/mean": torch.mean(sequence_reward).detach().item(),
        f"{prefix}/rewards/max": torch.max(sequence_reward).detach().item(),
        f"{prefix}/rewards/min": torch.min(sequence_reward).detach().item(),
        # adv
        f"{prefix}/advantages/mean": torch.mean(valid_adv).detach().item(),
        f"{prefix}/advantages/max": torch.max(valid_adv).detach().item(),
        f"{prefix}/advantages/min": torch.min(valid_adv).detach().item(),
        # returns
        f"{prefix}/returns/mean": torch.mean(valid_returns).detach().item(),
        f"{prefix}/returns/max": torch.max(valid_returns).detach().item(),
        f"{prefix}/returns/min": torch.min(valid_returns).detach().item(),
        **(
            {
                # values - always use critic prefix for these as they're critic-specific
                "critic/values/mean": torch.mean(valid_values).detach().item(),
                "critic/values/max": torch.max(valid_values).detach().item(),
                "critic/values/min": torch.min(valid_values).detach().item(),
                # vf explained var
                "critic/vf_explained_var": (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
            }
            if use_critic
            else {}
        ),
        # response length
        "response_length/num_images": torch.mean(num_images).detach().item(),
        "response_length/mean": torch.mean(response_length).detach().item(),
        "response_length/max": torch.max(response_length).detach().item(),
        "response_length/min": torch.min(response_length).detach().item(),
        "response_length/clip_ratio": torch.mean(torch.eq(response_length, max_response_length).float())
        .detach()
        .item(),
        # prompt length
        "prompt_length/mean": torch.mean(prompt_length).detach().item(),
        "prompt_length/max": torch.max(prompt_length).detach().item(),
        "prompt_length/min": torch.min(prompt_length).detach().item(),
        "prompt_length/clip_ratio": torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }
    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: Dict[str, float]) -> Dict[str, Any]:
    """Compute timing metrics with support for stepwise and legacy batches.

    - Legacy (2D): expects batch.batch["response_mask"] and batch.batch["attention_mask"].
    - Stepwise (nested): sums response_mask across nested per-step tensors; overall tokens come from
      meta_info["global_token_num"] computed earlier.
    """
    use_stepwise = batch.meta_info.get("use_stepwise_logprob", False)

    if use_stepwise:
        # Sum response tokens across all steps per trajectory
        if "response_mask" not in batch.non_tensor_batch:
            raise KeyError("In stepwise mode, 'response_mask' must be present in non_tensor_batch")
        num_response_tokens = 0
        resp_mask_nested = batch.non_tensor_batch["response_mask"]
        for traj_masks in resp_mask_nested:
            for m in traj_masks:
                if not isinstance(m, torch.Tensor):
                    raise TypeError("Stepwise response_mask elements must be torch.Tensor")
                num_response_tokens += int(m.sum().item())
    else:
        num_response_tokens = int(torch.sum(batch.batch["response_mask"]).item())

    if "global_token_num" not in batch.meta_info:
        raise KeyError("'global_token_num' missing in meta_info; trainer should populate it before metrics")
    num_overall_tokens = int(sum(batch.meta_info["global_token_num"]))
    # Map sections to token counts used for normalization
    num_tokens_of_section = {
        **dict.fromkeys(["gen", "reward"], num_response_tokens),
        **dict.fromkeys(
            ["ref", "old", "values", "adv", "update_critic", "update_actor"],
            num_overall_tokens,
        ),
    }
    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_token_ms/{name}": timing_raw[name] * 1000 / num_tokens_of_section[name]
            for name in set(num_tokens_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: Dict[str, float], n_gpus: int) -> Dict[str, Any]:
    total_num_tokens = sum(batch.meta_info["global_token_num"])
    time = timing_raw["step"]
    return {
        "perf/total_num_tokens": total_num_tokens,
        "perf/time_per_step": time,
        "perf/throughput": total_num_tokens / (time * n_gpus),
    }


def compute_step_grpo_metrics(
    flat: DataProto,
    batch: DataProto,
    enable_trace_replacement: bool = False
) -> Dict[str, Any]:
    """
    Compute all step-GRPO metrics including rewards, advantages, and log probabilities.

    Args:
        flat: Flattened step-level DataProto (chronologically ordered) with:
            - flat.batch["advantages"]: [num_steps, seq_len] - broadcasted per step
            - flat.batch["response_mask"]: [num_steps, seq_len]
            - flat.batch["old_log_probs"]: [num_steps, seq_len]
            - flat.non_tensor_batch["step_returns"]: [num_steps] - step discounted returns
            - flat.non_tensor_batch["trace_index"]: [num_steps] - trajectory mapping
            - flat.non_tensor_batch["is_expert_step"]: [num_steps] - expert marker (optional)
            Note: Steps are in chronological order (grouped by trace, ordered by step_idx)
        batch: Original trajectory-level DataProto with:
            - batch.batch["eval_results"]: [num_traj] - task success scores
            - batch.batch["rewards"]: [num_traj] - combined training signal
            - batch.non_tensor_batch["task_id"]: [num_traj] - task identifiers
        enable_trace_replacement: Whether trace replacement OR LUFFY mode is enabled
            (both use off-policy traces and should log expert trace metrics)

    Returns:
        Dictionary of all step-GRPO metrics

    Note:
        This function is order-agnostic - it uses trace_index for grouping and performs
        aggregate statistics, so it works correctly regardless of step ordering. However,
        as of the centralized reordering refactor, flat batch is always chronologically
        ordered for consistency across all consumers.
    """
    metrics = {}

    # ============================================================
    # 1. TRAJECTORY-LEVEL REWARD METRICS
    # ============================================================
    traj_eval = batch.batch["eval_results"]  # [num_traj]
    traj_total = batch.batch["rewards"]  # [num_traj]

    metrics.update({
        "reward/eval_results": traj_eval.mean().item(),
        "reward/total": traj_total.mean().item(),
    })

    # ============================================================
    # 2. STEP-LEVEL RETURN METRICS (optional - may be disabled)
    # ============================================================
    step_returns = flat.non_tensor_batch.get("step_returns", None)
    if step_returns is not None:
        if isinstance(step_returns, np.ndarray):
            step_returns = torch.from_numpy(step_returns)

        metrics.update({
            "reward/step_return_mean": step_returns.mean().item(),
            "reward/step_return_max": step_returns.max().item(),
            "reward/step_return_min": step_returns.min().item(),
            "reward/step_return_std": step_returns.std().item() if len(step_returns) > 1 else 0.0,
        })

    # ============================================================
    # 3. STEP-LEVEL ADVANTAGE METRICS
    # ============================================================
    advantages = flat.batch["advantages"]  # [num_steps, seq_len] - broadcasted
    response_mask = flat.batch["response_mask"]  # [num_steps, seq_len]

    # Extract per-step advantages (first valid token, since all are same)
    num_steps = advantages.shape[0]
    step_advantages = []

    for step_idx in range(num_steps):
        step_mask = response_mask[step_idx].bool()
        if step_mask.any():
            first_valid_idx = step_mask.nonzero()[0].item()
            step_advantages.append(advantages[step_idx, first_valid_idx].item())

    if step_advantages:
        step_advantages = torch.tensor(step_advantages, device=advantages.device)
        metrics.update({
            "grpo/step_advantage_mean": step_advantages.mean().item(),
            "grpo/step_advantage_max": step_advantages.max().item(),
            "grpo/step_advantage_min": step_advantages.min().item(),
            "grpo/step_advantage_std": step_advantages.std().item() if len(step_advantages) > 1 else 0.0,
        })

    # ============================================================
    # 4. LOG PROBABILITY METRICS
    # ============================================================
    if "old_log_probs" in flat.batch:
        old_log_probs = flat.batch["old_log_probs"]  # [num_steps, seq_len]

        # Mask to valid response tokens
        valid_log_probs = old_log_probs * response_mask
        total_valid_tokens = response_mask.sum()

        if total_valid_tokens > 0:
            # Average log prob per token (across all valid tokens)
            avg_log_prob_all = valid_log_probs.sum() / total_valid_tokens
            metrics["actor/avg_log_prob_all"] = avg_log_prob_all.item()

            # Separate by trace type
            trace_index = torch.from_numpy(flat.non_tensor_batch["trace_index"]).to(old_log_probs.device)

            # Success traces: Use ORIGINAL eval_results (before trace replacement)
            # This ensures we only count originally successful rollout traces, not replaced expert traces
            success_threshold = 0.5
            if "original_eval_results" in batch.non_tensor_batch:
                "Using original eval_results to determine success traces"
                # Use original eval_results saved before trace replacement (already a tensor)
                original_eval = batch.non_tensor_batch["original_eval_results"].to(old_log_probs.device)
                is_success_trace = (original_eval >= success_threshold)  # [num_traj]
            else:
                # Fallback to current eval_results if original not saved (e.g., no trace replacement)
                is_success_trace = (batch.batch["eval_results"] >= success_threshold)  # [num_traj]

            is_success_step = is_success_trace[trace_index]  # [num_steps]

            # Compute success trace log prob (only originally successful traces) = ON-POLICY
            success_mask = is_success_step.unsqueeze(1).expand_as(response_mask) * response_mask
            success_tokens = success_mask.sum()
            if success_tokens > 0:
                # Extract valid success log probs for detailed stats
                success_log_probs_masked = old_log_probs.masked_select(success_mask.bool())
                metrics["actor/onpolicy_log_prob_avg"] = success_log_probs_masked.mean().item()
                metrics["actor/onpolicy_log_prob_min"] = success_log_probs_masked.min().item()
                metrics["actor/onpolicy_log_prob_max"] = success_log_probs_masked.max().item()
                metrics["actor/onpolicy_log_prob_std"] = success_log_probs_masked.std().item() if success_log_probs_masked.numel() > 1 else 0.0
                metrics["actor/num_onpolicy_traces"] = is_success_trace.sum().item()
                # Keep backward compatible key
                metrics["actor/avg_log_prob_success"] = success_log_probs_masked.mean().item()
                metrics["actor/num_success_traces"] = is_success_trace.sum().item()

            # Expert/off-policy traces (if trace replacement or LUFFY mode enabled) = OFF-POLICY
            if enable_trace_replacement and "is_expert_step" in flat.non_tensor_batch:
                is_expert_step = torch.from_numpy(flat.non_tensor_batch["is_expert_step"]).to(old_log_probs.device)

                expert_mask = is_expert_step.unsqueeze(1).expand_as(response_mask) * response_mask
                expert_tokens = expert_mask.sum()
                if expert_tokens > 0:
                    # Extract valid expert log probs for detailed stats
                    expert_log_probs_masked = old_log_probs.masked_select(expert_mask.bool())
                    metrics["actor/offpolicy_log_prob_avg"] = expert_log_probs_masked.mean().item()
                    metrics["actor/offpolicy_log_prob_min"] = expert_log_probs_masked.min().item()
                    metrics["actor/offpolicy_log_prob_max"] = expert_log_probs_masked.max().item()
                    metrics["actor/offpolicy_log_prob_std"] = expert_log_probs_masked.std().item() if expert_log_probs_masked.numel() > 1 else 0.0
                    # Keep backward compatible key
                    metrics["actor/avg_log_prob_expert"] = expert_log_probs_masked.mean().item()
                    # Count number of unique expert traces
                    expert_trace_indices = trace_index[is_expert_step]
                    if len(expert_trace_indices) > 0:
                        metrics["actor/num_offpolicy_traces"] = len(torch.unique(expert_trace_indices))
                        metrics["actor/num_expert_traces"] = len(torch.unique(expert_trace_indices))

    # ============================================================
    # 4.5 ENTROPY METRICS (on-policy vs off-policy)
    # ============================================================
    if "entropy" in flat.batch:
        entropy = flat.batch["entropy"]  # [num_steps, seq_len]

        # All tokens entropy
        valid_entropy = entropy * response_mask
        total_valid_tokens = response_mask.sum()
        if total_valid_tokens > 0:
            all_entropy_masked = entropy.masked_select(response_mask.bool())
            metrics["actor/entropy_avg"] = all_entropy_masked.mean().item()
            metrics["actor/entropy_min"] = all_entropy_masked.min().item()
            metrics["actor/entropy_max"] = all_entropy_masked.max().item()
            metrics["actor/entropy_std"] = all_entropy_masked.std().item() if all_entropy_masked.numel() > 1 else 0.0

            # On-policy entropy (success traces)
            if "old_log_probs" in flat.batch:
                trace_index = torch.from_numpy(flat.non_tensor_batch["trace_index"]).to(entropy.device)
                success_threshold = 0.5
                if "original_eval_results" in batch.non_tensor_batch:
                    original_eval = batch.non_tensor_batch["original_eval_results"].to(entropy.device)
                    is_success_trace = (original_eval >= success_threshold)
                else:
                    is_success_trace = (batch.batch["eval_results"] >= success_threshold)
                is_success_step = is_success_trace[trace_index]
                success_mask = is_success_step.unsqueeze(1).expand_as(response_mask) * response_mask

                if success_mask.sum() > 0:
                    onpolicy_entropy_masked = entropy.masked_select(success_mask.bool())
                    metrics["actor/onpolicy_entropy_avg"] = onpolicy_entropy_masked.mean().item()
                    metrics["actor/onpolicy_entropy_min"] = onpolicy_entropy_masked.min().item()
                    metrics["actor/onpolicy_entropy_max"] = onpolicy_entropy_masked.max().item()
                    metrics["actor/onpolicy_entropy_std"] = onpolicy_entropy_masked.std().item() if onpolicy_entropy_masked.numel() > 1 else 0.0

                # Off-policy entropy (expert traces)
                if enable_trace_replacement and "is_expert_step" in flat.non_tensor_batch:
                    is_expert_step = torch.from_numpy(flat.non_tensor_batch["is_expert_step"]).to(entropy.device)
                    expert_mask = is_expert_step.unsqueeze(1).expand_as(response_mask) * response_mask

                    if expert_mask.sum() > 0:
                        offpolicy_entropy_masked = entropy.masked_select(expert_mask.bool())
                        metrics["actor/offpolicy_entropy_avg"] = offpolicy_entropy_masked.mean().item()
                        metrics["actor/offpolicy_entropy_min"] = offpolicy_entropy_masked.min().item()
                        metrics["actor/offpolicy_entropy_max"] = offpolicy_entropy_masked.max().item()
                        metrics["actor/offpolicy_entropy_std"] = offpolicy_entropy_masked.std().item() if offpolicy_entropy_masked.numel() > 1 else 0.0

    # ============================================================
    # 5. RESPONSE LENGTH STATISTICS
    # ============================================================
    # Compute from ORIGINAL UNPADDED nested structure (not padded flat batch)
    num_actual_traces = len(batch.non_tensor_batch["input_ids"])
    total_actual_steps = sum(len(batch.non_tensor_batch["input_ids"][i])
                             for i in range(num_actual_traces))

    # Count total response tokens from unpadded nested structure
    total_response_tokens = 0
    for trace_idx in range(num_actual_traces):
        for step_rmask in batch.non_tensor_batch["response_mask"][trace_idx]:
            total_response_tokens += int(step_rmask.sum().item())

    # Compute averages
    avg_response_per_step = total_response_tokens / total_actual_steps
    avg_steps_per_trace = total_actual_steps / num_actual_traces

    metrics.update({
        "response_length/avg_per_step": avg_response_per_step,
        "response_length/avg_steps_per_trace": avg_steps_per_trace,
    })

    # ============================================================
    # 6. GROUP STATISTICS
    # ============================================================
    task_ids = batch.non_tensor_batch["task_id"]
    if hasattr(task_ids, 'tolist'):
        task_ids = task_ids.tolist()

    reward_std_by_group = []
    for task_id in set(task_ids):
        task_mask = np.array([tid == task_id for tid in task_ids])
        task_rewards = batch.batch["rewards"][task_mask]
        if len(task_rewards) > 1:
            reward_std_by_group.append(task_rewards.std().item())

    num_invalid_groups = sum(1 for std in reward_std_by_group if std < 0.01)
    metrics["reward/num_invalid_group"] = num_invalid_groups

    return metrics
