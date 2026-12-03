"""
Stepwise batch flattening and preparation utilities.

This module provides functions for flattening nested stepwise data structures
and preparing them for training with advantage computation.
"""

import logging
import numpy as np
import torch
from typing import List, Dict, Tuple

from verl.protocol import DataProto


def _compute_step_level_advantage(
    step_returns: torch.Tensor,
    step_task_ids_arr,
    step_index_t: torch.Tensor,
    response_mask_step: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Compute step-level advantage by grouping steps by (task_id, step_index).

    NOTE: This function is currently NOT USED because step-level advantage
    based on discounted terminal return is redundant with trace-level advantage.
    Analysis: When reward is only at terminal state, A_step ≈ A_E for same-length
    traces, or introduces trajectory-length confound for variable-length traces.

    This function is preserved for future use with dense rewards (e.g., progress reward).

    Args:
        step_returns: [S] step-level returns (e.g., discounted terminal reward + progress)
        step_task_ids_arr: array of task IDs per step
        step_index_t: [S] step index within each trajectory
        response_mask_step: [S, L] response mask
        device: torch device

    Returns:
        step_adv_token: [S, L] token-level step advantage
    """
    from verl.trainer.core_step_grpo import compute_step_advantage

    # Build step grouping by (task_id, step_index)
    if step_task_ids_arr is not None:
        step_task_ids = step_task_ids_arr.tolist() if hasattr(step_task_ids_arr, "tolist") else list(step_task_ids_arr)
    else:
        step_task_ids = [None for _ in range(step_index_t.shape[0])]

    pair_to_gid = {}
    gid_steps = []
    for tid, si in zip(step_task_ids, step_index_t.tolist()):
        key = (tid, int(si))
        if key not in pair_to_gid:
            pair_to_gid[key] = len(pair_to_gid)
        gid_steps.append(pair_to_gid[key])
    group_index_steps = torch.tensor(gid_steps, dtype=torch.long, device=device)

    # Compute step-level advantages
    step_adv_token = compute_step_advantage(
        step_scores=step_returns,
        group_index=group_index_steps,
        response_mask=response_mask_step,
    )

    return step_adv_token


def flatten_stepwise_to_steps(data: DataProto) -> Tuple[List[Dict], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Flatten nested stepwise data to flat list of steps.

    Converts 3D nested structure [num_traces][num_steps][seq_len] into
    a flat list of steps with mapping tensors for reconstruction.

    Args:
        data: DataProto with nested structure in non_tensor_batch
            Expected keys: input_ids, attention_mask, position_ids, labels,
                          responses, response_mask
            Optional: obs_messages (reconstruction mode) or
                     multi_modal_inputs (direct mode)

    Returns:
        steps: List of step dicts, each containing:
               - input_ids, attention_mask, position_ids, labels, responses, response_mask
               - obs_messages (if reconstruction mode) or multi_modal_inputs (if direct mode)
        trace_index: [num_steps] tensor mapping step → trace ID
        step_index: [num_steps] tensor with step number within trace
        step_length: [num_steps] tensor with sequence length per step
    """
    ntb = data.non_tensor_batch
    trace_level_input_ids = ntb.get("input_ids")
    assert trace_level_input_ids is not None, "Missing input_ids in non_tensor_batch for stepwise flattening"
    num_traces = len(trace_level_input_ids)

    steps = []
    trace_idx_list = []
    step_idx_list = []
    step_len_list = []

    def get_nested(key: str, trace_idx: int, step_idx: int):
        if key in ntb and trace_idx < len(ntb[key]) and step_idx < len(ntb[key][trace_idx]):
            value = ntb[key][trace_idx][step_idx]
            # Return value as-is, don't convert types
            return value
        return None

    # Determine which multi-modal key is present
    has_obs_messages = "obs_messages" in ntb
    has_multi_modal_inputs = "multi_modal_inputs" in ntb

    for trace_idx in range(num_traces):
        step_input_ids_list = ntb["input_ids"][trace_idx]
        num_steps_in_trace = len(step_input_ids_list)
        for step_idx in range(num_steps_in_trace):
            ids_tensor = get_nested("input_ids", trace_idx, step_idx)
            assert isinstance(ids_tensor, torch.Tensor), "input_ids per step must be torch.Tensor"
            step_len = int(ids_tensor.size(-1))
            step = {
                "input_ids": ids_tensor,
                "attention_mask": get_nested("attention_mask", trace_idx, step_idx),
                "position_ids": get_nested("position_ids", trace_idx, step_idx),
                "labels": get_nested("labels", trace_idx, step_idx),
                "responses": get_nested("responses", trace_idx, step_idx),
                "response_mask": get_nested("response_mask", trace_idx, step_idx),
            }

            # Add multi-modal data with correct key based on mode
            if has_obs_messages:
                # NEW PATH: obs_messages for reconstruction
                obs = get_nested("obs_messages", trace_idx, step_idx)
                step["obs_messages"] = obs if obs is not None else []
            elif has_multi_modal_inputs:
                # OLD PATH: multi_modal_inputs (pixel_values)
                mm = get_nested("multi_modal_inputs", trace_idx, step_idx)
                step["multi_modal_inputs"] = mm if mm is not None else {}

            steps.append(step)
            trace_idx_list.append(trace_idx)
            step_idx_list.append(step_idx)
            step_len_list.append(step_len)

    device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
    trace_index = torch.tensor(trace_idx_list, dtype=torch.long, device=device)
    step_index = torch.tensor(step_idx_list, dtype=torch.long, device=device)
    step_length = torch.tensor(step_len_list, dtype=torch.long, device=device)
    return steps, trace_index, step_index, step_length


def build_trace_response_mask(
    trace_index_tensor: torch.Tensor,
    step_index_tensor: torch.Tensor,
    step_length_tensor: torch.Tensor,
    step_response_mask_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Build trace-level response mask from step-level masks.

    Reconstructs the original trace-level response masks by concatenating
    step-level masks in the correct order, then left-padding to uniform length.

    Args:
        trace_index_tensor: [num_steps] mapping step → trace ID
        step_index_tensor: [num_steps] step number within trace
        step_length_tensor: [num_steps] sequence length per step
        step_response_mask_tensor: [num_steps, max_seq_len] step-level response masks

    Returns:
        trace_response_mask: [num_traces, max_trace_len] float tensor (left-padded)
    """
    if not isinstance(trace_index_tensor, torch.Tensor):
        device = step_response_mask_tensor.device
        trace_index_tensor = torch.tensor(trace_index_tensor, device=device)
        step_index_tensor = torch.tensor(step_index_tensor, device=device)
        step_length_tensor = torch.tensor(step_length_tensor, device=device)
    num_traces = int(trace_index_tensor.max().item()) + 1 if trace_index_tensor.numel() > 0 else 0
    trace_to_step_pairs = [[] for _ in range(num_traces)]
    for step_row_index in range(step_response_mask_tensor.size(0)):
        trace_to_step_pairs[int(trace_index_tensor[step_row_index].item())].append((int(step_index_tensor[step_row_index].item()), step_row_index))
    for trace_id in range(num_traces):
        trace_to_step_pairs[trace_id].sort(key=lambda x: x[0])
    per_trace_masks = []
    max_trace_length = 0
    for trace_id in range(num_traces):
        parts = []
        for _, step_row_index in trace_to_step_pairs[trace_id]:
            step_len = int(step_length_tensor[step_row_index].item())
            if step_len <= 0:
                continue
            parts.append(step_response_mask_tensor[step_row_index, -step_len:])
        concatenated_mask = torch.cat(parts, dim=0) if parts else torch.zeros(0, dtype=step_response_mask_tensor.dtype, device=step_response_mask_tensor.device)
        per_trace_masks.append(concatenated_mask)
        if concatenated_mask.numel() > max_trace_length:
            max_trace_length = concatenated_mask.numel()
    padded = []
    for mask_vec in per_trace_masks:
        pad_tokens = max_trace_length - mask_vec.numel()
        if pad_tokens > 0:
            padded.append(torch.nn.functional.pad(mask_vec, (pad_tokens, 0), value=0.0))
        else:
            padded.append(mask_vec)
    # Return as float tensor for backward compatibility with loss computation
    result = torch.stack(padded, dim=0) if padded else torch.zeros(0, 0, device=step_response_mask_tensor.device)
    return result


def reorder_flat_batch_to_original(flat: DataProto) -> DataProto:
    """
    Reorder flat batch steps back to original chronological order.

    The flat batch may have steps reordered for training efficiency (balancing, etc.).
    This function uses trace_index and step_index to restore chronological order:
    - Group steps by trace_idx
    - Sort each trace's steps by step_idx
    - Rebuild flat batch in correct order

    Args:
        flat: Flattened batch (potentially reordered)

    Returns:
        Reordered flat batch with steps in chronological order
    """
    # Extract mapping arrays
    trace_index = flat.non_tensor_batch["trace_index"]  # [num_steps]
    step_index = flat.non_tensor_batch["step_index"]    # [num_steps]

    # Build list of (trace_idx, step_idx, original_position) tuples
    step_info = []
    for pos in range(len(trace_index)):
        step_info.append((
            int(trace_index[pos]),
            int(step_index[pos]),
            pos
        ))

    # Sort by (trace_idx, step_idx) to get chronological order
    step_info.sort(key=lambda x: (x[0], x[1]))

    # Extract reordering indices
    reorder_indices = [x[2] for x in step_info]

    # Reorder all tensors in flat.batch (handle both TensorDict and regular dict)
    reordered_batch_dict = {}
    for key, tensor in flat.batch.items():
        if isinstance(tensor, torch.Tensor):
            reordered_batch_dict[key] = tensor[reorder_indices]
        else:
            reordered_batch_dict[key] = tensor  # Keep non-tensor as is

    # Create TensorDict if original was TensorDict, otherwise use dict
    from tensordict import TensorDict
    if isinstance(flat.batch, TensorDict):
        reordered_batch = TensorDict(reordered_batch_dict, batch_size=[len(reorder_indices)])
    else:
        reordered_batch = reordered_batch_dict

    # Reorder all arrays in flat.non_tensor_batch
    reordered_non_tensor = {}
    for key, value in flat.non_tensor_batch.items():
        if isinstance(value, np.ndarray):
            reordered_non_tensor[key] = value[reorder_indices]
        elif isinstance(value, list):
            reordered_non_tensor[key] = [value[i] for i in reorder_indices]
        else:
            reordered_non_tensor[key] = value

    # Create new DataProto with reordered data
    reordered_flat = DataProto(
        batch=reordered_batch,
        non_tensor_batch=reordered_non_tensor,
        meta_info=flat.meta_info.copy() if flat.meta_info else {}
    )

    return reordered_flat


def prepare_stepwise_flat_batch(batch: DataProto, config) -> DataProto:
    """Prepare stepwise batch for flatten mode by flattening nested steps and computing advantages.

    Args:
        batch: Input DataProto with nested stepwise data

    Returns:
        Tuple of (processed_batch, flat_step_proto)
    """
    # Flatten nested stepwise to flat steps (2D) if requested, so both old/new log_probs share the same batch
    # Preserve per-trace rewards for trace-level advantage computation
    orig_trace_rewards = batch.batch.get("rewards") if hasattr(batch, 'batch') and batch.batch is not None else None
    steps, trace_index, step_index, step_length = flatten_stepwise_to_steps(batch)
    pad_token_id = batch.meta_info.get("pad_token_id", 0)
    # Use shared utility function for consistency with rollout cluster
    from verl.utils.torch_functional import left_pad_steps_to_batch
    flat = left_pad_steps_to_batch(steps, pad_token_id=pad_token_id)

    # LOG: Input_ids length statistics BEFORE padding
    input_ids_lengths = [step["input_ids"].size(-1) for step in steps]
    max_length = max(input_ids_lengths)
    avg_length = sum(input_ids_lengths) / len(input_ids_lengths)
    logging.info(f"[Flatten Stats] Before padding: {len(steps)} steps, max_length={max_length}, avg_length={avg_length:.1f}")

    # VERIFY: Each step should contain exactly one image in multimodal data
    if "multi_modal_inputs" in steps[0]:
        # Direct mode: check pixel_values
        for step_idx, step in enumerate(steps):
            mm_inputs = step.get("multi_modal_inputs", {})
            if isinstance(mm_inputs, dict) and "pixel_values" in mm_inputs:
                pixel_values = mm_inputs["pixel_values"]
                if isinstance(pixel_values, torch.Tensor):
                    num_images = pixel_values.size(0)  # First dim is batch/image count
                    if num_images != 1:
                        logging.warning(f"[MultiModal Check] Step {step_idx}: Expected 1 image, found {num_images} in pixel_values")
    elif "obs_messages" in steps[0]:
        # Reconstruction mode: check obs_messages image count
        for step_idx, step in enumerate(steps):
            obs_messages = step.get("obs_messages", [])
            if isinstance(obs_messages, list):
                # Count ACTUAL image content items (type=="image"), not string matches
                image_count = 0
                for msg in obs_messages:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        content_list = msg.get("content", [])
                        if isinstance(content_list, list):
                            image_count += sum(1 for content in content_list
                                             if isinstance(content, dict) and content.get("type") == "image")
                if image_count != 1:
                    logging.warning(f"[MultiModal Check] Step {step_idx}: Found {image_count} images in obs_messages (expected 1 per step)")

    # Attach mapping arrays for reconstruction on actor/trainer as needed
    flat.non_tensor_batch["trace_index"] = trace_index.detach().cpu().numpy()
    flat.non_tensor_batch["step_index"] = step_index.detach().cpu().numpy()
    flat.non_tensor_batch["step_length"] = step_length.detach().cpu().numpy()

    # Propagate expert trace marker to step-level if trace replacement is enabled
    if "is_expert_trace" in batch.non_tensor_batch:
        is_expert_per_trace = batch.non_tensor_batch["is_expert_trace"]
        trace_index_np = trace_index.detach().cpu().numpy()
        is_expert_per_step = is_expert_per_trace[trace_index_np]
        flat.non_tensor_batch["is_expert_step"] = is_expert_per_step

    # Precompute deterministic trace-level tensors on trainer and keep
    # them out of DataProto's batch/non_tensor_batch to avoid DP chunking.
    # We'll pass them separately as `trace_level_tensors` during update_actor.
    trace_rmask = build_trace_response_mask(
        trace_index, step_index, step_length, flat.batch["response_mask"]
    )

    # Check if we have uid for trace-level advantage computation (in meta_info or non_tensor_batch)
    has_uid = "uid" in batch.meta_info or "uid" in batch.non_tensor_batch

    if orig_trace_rewards is not None and has_uid:
        # Compute trace-level advantages using core_step_grpo
        from verl.trainer.core_step_grpo import compute_trace_advantage
        trace_rewards = orig_trace_rewards.to(trace_rmask.device)
        # Compute token-level scores for step-GRPO using flat mapping
        # Force CPU computation to avoid GPU memory pressure on entry node
        # Workers will move data to GPU when needed
        device = torch.device("cpu")
        response_mask_step = flat.batch["response_mask"].to(device)
        traj_index = torch.tensor(flat.non_tensor_batch["trace_index"], dtype=torch.long, device=device)
        step_index_t = torch.tensor(flat.non_tensor_batch["step_index"], dtype=torch.long, device=device)
        step_length_t = torch.tensor(flat.non_tensor_batch["step_length"], dtype=torch.long, device=device)
        from verl.trainer.core_step_grpo import step_grpo_token_level_score_compute
        flat.batch["token_level_scores"] = step_grpo_token_level_score_compute(
            traj_index=traj_index,
            step_index=step_index_t,
            step_length=step_length_t,
            response_mask=response_mask_step,
            trace_rewards=trace_rewards.to(device),
            success_threshold=0.0,
        )

        # Episode advantages: use per-trace scalar rewards directly with trace_rmask

        # Group by task_id for episode normalization
        # Read from non_tensor_batch (trace-level)
        trace_task_ids_arr = batch.non_tensor_batch.get("task_id", None)
        if trace_task_ids_arr is not None:
            trace_task_ids = trace_task_ids_arr.tolist() if hasattr(trace_task_ids_arr, "tolist") else list(trace_task_ids_arr)
        else:
            # Fallback for batches without task_id
            trace_task_ids = [None for _ in range(len(batch))]

        unique_ids = {}
        gid_list = []
        for tid in trace_task_ids:
            if tid not in unique_ids:
                unique_ids[tid] = len(unique_ids)
            gid_list.append(unique_ids[tid])
        group_index_trace = torch.tensor(gid_list, dtype=torch.long, device=trace_rmask.device)

        # Log task-grouped trace rewards before computing advantages
        print(f"\n=== Trace Advantage Computation ===")
        print(f"trace_rewards: {trace_rewards}")
        print(f"group_index_trace: {group_index_trace}")

        unique_tasks = torch.unique(group_index_trace)
        print(f"\n[Trace Rewards per Task Group]")
        for task_gid in unique_tasks[:16]:  # Limit to first 16 groups
            task_mask = (group_index_trace == task_gid)
            task_rewards = trace_rewards[task_mask]
            print(f"  Task group {task_gid.item()}: rewards={task_rewards.tolist()}, mean={task_rewards.mean().item():.4f}, std={task_rewards.std().item():.4f}")

        A_E_trace_scalar = compute_trace_advantage(
            trace_rewards=trace_rewards,
            group_index=group_index_trace,
        )

        print(f"trace_level advantage {A_E_trace_scalar}")

    # Note: task_id/uid are NOT expanded to step-level as they're only used at trace-level
    # (accessed from original batch.non_tensor_batch or batch.meta_info, not flat.non_tensor_batch)

    # Copy original meta_info to preserve temperature and other keys
    # (left_pad_steps_to_batch creates new DataProto with empty meta_info)
    flat.meta_info.update(batch.meta_info)

    # Override/add algorithm config for GRPO group normalization on flat
    flat.meta_info["rollout_n"] = config.worker.rollout.n
    flat.meta_info["adv_estimator"] = "step_grpo"

    # Compute global_token_num (total tokens per trace)
    # Compute from nested attention masks
    if "attention_mask" in batch.non_tensor_batch:
        attn_nested = batch.non_tensor_batch["attention_mask"]
        global_token_num = []
        for traj_masks in attn_nested:
            total = 0
            for m in traj_masks:
                if isinstance(m, torch.Tensor):
                    total += int(m.sum().item())
            global_token_num.append(total)
        flat.meta_info["global_token_num"] = global_token_num

    # Precompute step-wise GRPO advantages (token-expanded per step row) using core_step_grpo
    if getattr(config.algorithm, "adv_estimator", None) == "step_grpo" and orig_trace_rewards is not None:
        # NOTE: compute_step_discounted_returns import removed - step returns computation disabled
        # from verl.trainer.core_step_grpo import compute_step_discounted_returns

        # Force CPU computation to avoid GPU memory pressure on entry node
        # Workers will move data to GPU when needed
        device = torch.device("cpu")
        response_mask_step = flat.batch["response_mask"].to(device)
        seqlen = response_mask_step.shape[1]

        # Tensorize mapping arrays
        traj_index = torch.tensor(flat.non_tensor_batch["trace_index"], dtype=torch.long, device=device)
        step_index_t = torch.tensor(flat.non_tensor_batch["step_index"], dtype=torch.long, device=device)
        step_length_t = torch.tensor(flat.non_tensor_batch["step_length"], dtype=torch.long, device=device)

        # Reward propagation: Assign trace rewards to step-level (sparse assignment)
        trace_rewards = orig_trace_rewards.to(device)
        num_steps = traj_index.shape[0]
        step_rewards = torch.zeros(num_steps, dtype=trace_rewards.dtype, device=device)

        # Find the last step of each trajectory
        unique_traj = torch.unique(traj_index)
        for traj_id in unique_traj:
            mask_traj = (traj_index == traj_id)
            steps_in_traj = step_index_t[mask_traj]
            max_step_idx = steps_in_traj.max()
            # Find position(s) where this trajectory has its last step
            is_last_step = torch.logical_and(mask_traj, step_index_t == max_step_idx)
            step_rewards[is_last_step] = trace_rewards[traj_id]

        logging.info(f"Propagated trace rewards to step-level in trainer")

        # Store trace-level rewards
        flat.batch["rewards"] = step_rewards
        print(f"step_rewards: {step_rewards}")

        # Handle eval_results expansion to step-level
        if "eval_results" in batch.batch:
            # eval_results already in batch.batch
            flat.batch["eval_results"] = batch.batch["eval_results"].to(device)[traj_index]

        # Use scalar episode advantage if computed above; otherwise fallback to zeros
        if 'A_E_trace_scalar' in locals() and A_E_trace_scalar is not None:
            A_E_trace_scalar = A_E_trace_scalar.to(device)
        else:
            A_E_trace_scalar = torch.zeros(len(batch), dtype=torch.float32, device=device)

        # Episode advantages per step (token-level): broadcast trace-level advantage to all steps
        A_E_per_step = A_E_trace_scalar[traj_index]  # [S]
        adv_episode_step = A_E_per_step.unsqueeze(1).expand(-1, seqlen) * response_mask_step

        # Use trace-level advantage only
        # Step-level advantage is disabled - see _compute_step_level_advantage() for preserved code
        flat.batch["advantages"] = adv_episode_step
        print(f"step-grpo adv (trace only): {flat.batch['advantages']}")

        # NOTE: Step-level advantage (grouped by task_id + step_index) is NOT used.
        # To re-enable, uncomment below:
        # step_adv_token = _compute_step_level_advantage(
        #     step_returns=step_returns,
        #     step_task_ids_arr=flat.non_tensor_batch.get("task_id", None),
        #     step_index_t=step_index_t,
        #     response_mask_step=response_mask_step,
        #     device=device,
        # )
        # omega = getattr(config.algorithm, "step_grpo_weight", 1.0)
        # flat.batch["advantages"] = adv_episode_step + float(omega) * step_adv_token

        # Cleanup: Remove fields not needed by dp_actor workers to save memory
        # step_length is only used for advantage computation above, not needed afterwards
        if "step_length" in flat.non_tensor_batch:
            del flat.non_tensor_batch["step_length"]

    return flat


