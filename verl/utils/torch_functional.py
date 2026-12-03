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
Contain small torch utilities
"""

from typing import List, Literal, Optional, Tuple, Union
import math

import torch
import torch.distributed
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.optim import Optimizer


try:
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

    FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = True
except ImportError:
    FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = False


@torch.compiler.disable()
def log_probs_from_logits_flash_attn(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    output = cross_entropy_loss(logits, labels, inplace_backward=True)
    if not isinstance(output, tuple):
        raise ValueError(
            "please make sure flash-attn>=2.4.3 where cross_entropy_loss returns Tuple[losses, z_losses]."
        )

    return -output[0]


def log_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute log probs on the label ids given logits.

    We may use torch compile to speed up computing.

    Args:
        logits (torch.Tensor): logits of the model, shape (batch_size, seqlen, vocab_size)
        labels (torch.Tensor): labels of the model, shape (batch_size, seqlen)

    Returns:
        torch.Tensor: log probs of the labels, shape (batch_size, seqlen)
    """
    batch_dim = logits.shape[:-1]
    vocab_dim = logits.shape[-1]
    logits = logits.contiguous().view(-1, vocab_dim)
    labels = labels.contiguous().view(-1)
    if FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE:
        output = log_probs_from_logits_flash_attn(logits, labels)
    else:  # fall back to torch kernel, upcast logits to fp32
        output = F.cross_entropy(logits.float(), labels, reduction="none")

    return output.view(*batch_dim)


def masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int = None, eps: float = 1e-8) -> torch.Tensor:
    """Compute mean of tensor with a masked values."""
    return (values * mask).sum(dim=dim) / (mask.sum(dim=dim) + eps)


def masked_var(values: torch.Tensor, mask: torch.Tensor, unbiased: bool = True) -> torch.Tensor:
    """Compute variance of tensor with masked values."""
    mean = masked_mean(values, mask)
    centered_values = values - mean
    variance = masked_mean(centered_values**2, mask)
    if unbiased:
        mask_sum = mask.sum()
        if mask_sum <= 1:
            print("The sum of the mask is less than one, which can cause a division by zero.")
            return variance

        bessel_correction = mask_sum / (mask_sum - 1)
        variance = variance * bessel_correction

    return variance


def masked_whiten(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Whiten values with masked values."""
    mean, var = masked_mean(values, mask), masked_var(values, mask)
    return (values - mean) * torch.rsqrt(var + eps)


def get_response_mask(
    response_ids: torch.Tensor, eos_token_id: Union[int, List[int]] = 2, dtype: torch.dtype = torch.long
):
    """Get the mask for the response ids, the mask will be 0 after the first eos token.

    eos_token_id can be int or list: 1 or [1, 2].
    ```
    e.g. eos_token = 1
    response_ids:  [0, 0, 2, 4, 3, 5, 1, 0, 0]
    response_mask: [1, 1, 1, 1, 1, 1, 1, 0, 0]
    ```
    """
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]

    response_mask = torch.zeros_like(response_ids, dtype=torch.bool)
    for token_id in eos_token_id:
        response_mask |= response_ids.eq(token_id)

    response_mask = response_mask.long()
    response_mask = (torch.cumsum(response_mask, dim=1) - response_mask).bool()
    response_mask = torch.logical_not(response_mask).to(dtype)
    return response_mask


def pad_2d_list_to_length(
    response: List[List[int]], pad_token_id: int, max_length: Optional[int] = None
) -> torch.Tensor:
    """Pad a 2D list (e.g. responses, log_probs) to a 2D tensor."""
    max_response_length = max(len(sub_list) for sub_list in response)
    if max_length is not None and max_length > max_response_length:
        target_length = max_length
    else:
        target_length = max_response_length

    padded_response = [tuple(sub_list) + (pad_token_id,) * (target_length - len(sub_list)) for sub_list in response]
    tensor = torch.tensor(padded_response)
    return tensor


def pad_sequence_to_length(
    tensor: torch.Tensor, max_seq_len: int, pad_token_id: int, left_pad: bool = False
) -> torch.Tensor:
    """Pad a nD tensors in the last dim to max_seq_len."""
    if tensor.size(-1) >= max_seq_len:
        return tensor

    pad_shape = list(tensor.shape)
    pad_shape[-1] = max_seq_len - tensor.size(-1)
    pad_tensor = torch.full(pad_shape, fill_value=pad_token_id, dtype=tensor.dtype, device=tensor.device)
    return torch.cat((pad_tensor, tensor), dim=-1) if left_pad else torch.cat((tensor, pad_tensor), dim=-1)


def postprocess_data(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    max_length: int,
    pad_token_id: int,
    left_pad: bool = True,
    truncation: Literal["left", "right", "error"] = "error",
    labels=None,
):
    """Pad or truncate data."""
    assert truncation in ["left", "right", "error"]
    seq_length = len(input_ids)
    if seq_length < max_length:
        input_ids = pad_sequence_to_length(
            input_ids, max_seq_len=max_length, pad_token_id=pad_token_id, left_pad=left_pad
        )
        attention_mask = pad_sequence_to_length(
            attention_mask, max_seq_len=max_length, pad_token_id=0, left_pad=left_pad
        )
        position_ids = pad_sequence_to_length(position_ids, max_seq_len=max_length, pad_token_id=0, left_pad=left_pad)
        if labels is not None:
            labels = pad_sequence_to_length(labels, max_seq_len=max_length, pad_token_id=-100, left_pad=left_pad)
    elif seq_length > max_length:
        if truncation == "left":  # actually, left truncation may not be reasonable
            input_ids = input_ids[..., -max_length:]
            attention_mask = attention_mask[..., -max_length:]
            position_ids = position_ids[..., -max_length:]
        elif truncation == "right":
            input_ids = input_ids[..., :max_length]
            attention_mask = attention_mask[..., :max_length]
            position_ids = position_ids[..., :max_length]
        elif truncation == "error":
            raise NotImplementedError(f"{seq_length} is larger than {max_length}.")
        else:
            raise NotImplementedError(f"Unknown truncation method {truncation}.")

    if labels is not None:
        return input_ids, attention_mask, position_ids, labels
    else:
        return input_ids, attention_mask, position_ids


def dynamic_pad_sequences(
    tensor_list: List[torch.Tensor], 
    pad_token_id: int = 0, 
    left_pad: bool = False
) -> torch.Tensor:
    """Dynamic padding for a list of tensors to the maximum length in the batch.
    Supports multi-dimensional tensors (e.g., 3D position_ids from Qwen2VL).
    
    Args:
        tensor_list: List of tensors to pad
        pad_token_id: Value to use for padding
        left_pad: Whether to pad on the left (True) or right (False)
        
    Returns:
        torch.Tensor: Stacked tensor with all sequences padded to max length
    """
    if not tensor_list:
        raise ValueError("tensor_list cannot be empty")
    
    # DEBUG: Log all tensor shapes to understand the problem
    import logging
    # logging.info("DEBUG: dynamic_pad_sequences input tensor shapes:")
    # for i, tensor in enumerate(tensor_list):
    #     logging.info(f"  Tensor {i}: {tensor.shape}")
    
    # Validate tensor compatibility
    if len(tensor_list) > 1:
        base_shape = tensor_list[0].shape[:-1]  # All dimensions except last
        for i, tensor in enumerate(tensor_list[1:], 1):
            if tensor.shape[:-1] != base_shape:
                raise ValueError(
                    f"Tensor {i} has incompatible shape {tensor.shape} vs expected {base_shape + (tensor.shape[-1],)}. "
                    f"All tensors must have the same shape except for the last dimension. "
                    f"Base shape from tensor 0: {base_shape}"
                )
    
    # Handle empty tensors (fast_rollout compatibility)
    processed_tensors = []
    has_empty_tensors = False
    
    for tensor in tensor_list:
        if tensor.size(-1) == 0:
            # Create minimal placeholder tensor for empty sequences
            has_empty_tensors = True
            min_shape = list(tensor.shape)
            min_shape[-1] = 1  # Set last dimension to 1
            min_tensor = torch.full(min_shape, fill_value=pad_token_id, dtype=tensor.dtype, device=tensor.device)
            processed_tensors.append(min_tensor)
        else:
            processed_tensors.append(tensor)
    
    if has_empty_tensors:
        import logging
        # logging.info(f"Dynamic padding: processed {sum(1 for t in tensor_list if t.size(-1) == 0)} empty tensors with min_length=1")
    
    # Check if all tensors have the same shape (no padding needed)
    shapes = [t.shape for t in processed_tensors]
    if all(s == shapes[0] for s in shapes):
        return torch.stack(processed_tensors, dim=0)
    
    # Use pad_sequence_to_length for consistent padding behavior
    max_length = max(t.size(-1) for t in processed_tensors)
    padded_tensors = []

    for tensor in processed_tensors:
        # Use pad_sequence_to_length for consistent padding implementation
        # This matches the behavior of _pad_tensor_to_target_shape
        padded_tensor = pad_sequence_to_length(tensor, max_length, pad_token_id, left_pad)
        padded_tensors.append(padded_tensor)

    return torch.stack(padded_tensors, dim=0)

def sync_dataproto_tensor_shapes(dataproto_list: List, pad_token_id: int = 0) -> List:
    """
    Synchronize tensor shapes across multiple DataProto objects to maximum dimensions.
    
    Extracted from K-round processor to be reusable. Only handles tensor data (batch field) 
    and preserves non_tensor_batch unchanged. This allows different DataProtos to have
    variable-length non-tensor data (like multi_modal_inputs with different image counts)
    while ensuring tensor data has consistent shapes for concatenation.
    
    Args:
        dataproto_list: List of DataProto objects to synchronize
        pad_token_id: Default padding token ID for input_ids
        
    Returns:
        List of DataProto objects with synchronized tensor shapes (moved to CPU)
    """
    from verl.protocol import DataProto
    from tensordict import TensorDict
    import gc
    import logging
    
    logger = logging.getLogger(__name__)
    
    if not dataproto_list:
        return dataproto_list
        
    # Early exit if no batch data
    if not any(dp.batch is not None for dp in dataproto_list):
        return dataproto_list
    
    # Move all tensors to CPU and track shapes
    logger.info("Moving tensors to CPU for shape synchronization...")
    cpu_results = []
    shape_tracker = {}  # key -> list of (idx, shape) tuples
    
    for idx, dataproto in enumerate(dataproto_list):
        if dataproto.batch is None:
            cpu_results.append(dataproto)
            continue
            
        # Move batch to CPU and track shapes
        cpu_batch = {}
        for key, tensor in dataproto.batch.items():
            if isinstance(tensor, torch.Tensor):
                # Move to CPU to free CUDA memory
                cpu_tensor = tensor.cpu()
                cpu_batch[key] = cpu_tensor
                
                if key not in shape_tracker:
                    shape_tracker[key] = []
                shape_tracker[key].append((idx, cpu_tensor.shape))
            else:
                cpu_batch[key] = tensor
        
        # Create new DataProto with CPU tensors
        batch_size = [cpu_batch[list(cpu_batch.keys())[0]].shape[0]]
        cpu_tensor_dict = TensorDict(source=cpu_batch, batch_size=batch_size)
        
        cpu_result = DataProto(
            batch=cpu_tensor_dict,
            non_tensor_batch=dataproto.non_tensor_batch,  # Preserved unchanged
            meta_info=dataproto.meta_info,
        )
        cpu_results.append(cpu_result)
    
    # Note: We do NOT call torch.cuda.empty_cache() here because it would
    # free ALL CUDA memory including vLLM's allocated memory (model weights,
    # KV cache, etc.). This would cause errors when processing the next request.
    # The memory from moved tensors will be freed naturally by Python's garbage
    # collector when the original GPU tensors go out of scope.
    
    # Only call garbage collection to clean up Python objects
    # gc.collect()
    logger.info("CPU offload complete - preserving vLLM GPU memory allocations")
    
    if not shape_tracker:
        logger.info("No tensors found - skipping sync")
        return cpu_results
    
    # Compute global max shapes
    global_max_shapes = {}
    for key, shape_list in shape_tracker.items():
        if not shape_list:
            continue
            
        # Initialize with first shape
        max_shape = list(shape_list[0][1])
        
        # Update max for each dimension (skip batch dim)
        for _, shape in shape_list[1:]:
            for dim_idx in range(1, min(len(shape), len(max_shape))):
                max_shape[dim_idx] = max(max_shape[dim_idx], shape[dim_idx])
        
        global_max_shapes[key] = max_shape
    
    logger.info(f"Global max shapes for tensor sync: {[(k, v) for k, v in global_max_shapes.items()]}")
    
    # Sync each DataProto's tensor shapes
    synced_results = []
    for idx, dataproto in enumerate(cpu_results):
        if dataproto.batch is None:
            synced_results.append(dataproto)
            continue
        
        synced_batch = {}
        needs_sync = False
        
        for key, tensor in dataproto.batch.items():
            if not isinstance(tensor, torch.Tensor):
                synced_batch[key] = tensor
                continue
            
            if key not in global_max_shapes:
                synced_batch[key] = tensor
                continue
            
            target_shape = global_max_shapes[key]
            current_shape = list(tensor.shape)
            
            # Check if padding is needed
            needs_padding = False
            for dim_idx in range(1, len(current_shape)):  # Skip batch dimension
                if dim_idx < len(target_shape) and current_shape[dim_idx] < target_shape[dim_idx]:
                    needs_padding = True
                    break
            
            if needs_padding:
                needs_sync = True
                synced_tensor = _pad_tensor_to_target_shape(tensor, target_shape, key, pad_token_id)
                synced_batch[key] = synced_tensor
                logger.info(f"Synced {key} from {current_shape} to {list(synced_tensor.shape)}")
            else:
                synced_batch[key] = tensor
        
        # Create new DataProto with synced tensors
        batch_size = [synced_batch[list(synced_batch.keys())[0]].shape[0]]
        synced_tensor_dict = TensorDict(source=synced_batch, batch_size=batch_size)
        
        synced_result = DataProto(
            batch=synced_tensor_dict,
            non_tensor_batch=dataproto.non_tensor_batch,  # Preserved unchanged
            meta_info=dataproto.meta_info,
        )
        synced_results.append(synced_result)
    
    logger.info("Tensor shape synchronization complete")
    return synced_results


def _pad_tensor_to_target_shape(tensor: torch.Tensor, target_shape: List[int], key: str, pad_token_id: int) -> torch.Tensor:
    """
    Helper function to pad tensor to target shape.
    Aligns with collate_fn_dataproto padding strategy for consistency.

    Args:
        tensor: Tensor to pad
        target_shape: Target shape to pad to
        key: Tensor key name (for determining pad value)
        pad_token_id: Default padding token ID

    Returns:
        Padded tensor
    """
    # Determine padding token based on key - MUST align with collate_fn_dataproto
    if key == "input_ids":
        pad_value = pad_token_id  # Configurable pad token
    elif key == "labels":
        pad_value = -100  # Labels use -100 for ignored positions
    elif key == "attention_mask":
        pad_value = 0  # Attention mask uses 0 for padding
    elif key == "position_ids":
        pad_value = 1  # Position IDs use 1 for padding (Qwen2-VL requirement)
    else:
        pad_value = 0  # Default for other tensors

    # Calculate target length (last dimension)
    target_length = target_shape[-1]

    # Use existing utility function for padding (left_pad=True matches collate_fn_dataproto)
    return pad_sequence_to_length(tensor, target_length, pad_value, left_pad=True)


def left_pad_steps_to_batch(steps: List[dict], pad_token_id: int):
    """
    Convert a list of step dictionaries into a left-padded batched DataProto object.

    Each step is padded on the left (at the sequence start) so that all step tensors
    have the same length, determined by the longest step in the batch. This method handles
    the following keys:

    - Tensor keys (batched and padded):
        input_ids, attention_mask, position_ids, labels, responses, response_mask

    - Non-tensor keys (batched as object arrays):
        multi_modal_inputs (passed through as a numpy array of dicts)

    Args:
        steps: List of dictionaries, each containing per-step tensors. Each dict should contain:
                {
                    "input_ids": Tensor,
                    "attention_mask": Tensor or None,
                    "position_ids": Tensor or None,
                    "labels": Tensor or None,
                    "responses": Tensor or None,
                    "response_mask": Tensor or None,
                    "multi_modal_inputs": dict (optional)
                }
        pad_token_id: Padding token id to use for "input_ids" and "responses".

    Returns:
        DataProto: Batched and padded tensor/non-tensor batch suitable for model input. The resulting
                    DataProto will have:
                        - batch["input_ids"], batch["attention_mask"], batch["position_ids"], batch["labels"],
                        batch["responses"], batch["response_mask"] as torch.Tensor, shape [batch, seqlen]
                        - non_tensor_batch["multi_modal_inputs"] as np.ndarray of dicts, shape [batch]
    """
    import numpy as np
    from verl.protocol import DataProto

    num_steps_total = len(steps)
    step_lengths = [int(step_item["input_ids"].size(-1)) for step_item in steps]
    max_step_length = max(step_lengths) if step_lengths else 1
    device = steps[0]["input_ids"].device if num_steps_total > 0 else (torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu"))

    def pad_ids(x, target_len):
        step_len = x.size(-1)
        if step_len == target_len:
            return x.to(device)
        out = torch.full((target_len,), pad_token_id, dtype=x.dtype, device=device)
        out[-step_len:] = x.to(device)
        return out

    def pad_attn(x, target_len):
        dtype = x.dtype if x is not None else torch.float32
        if x is None:
            return torch.zeros((target_len,), dtype=dtype, device=device)
        step_len = x.size(-1)
        if step_len == target_len:
            return x.to(device)
        out = torch.zeros((target_len,), dtype=dtype, device=device)
        out[-step_len:] = x.to(device)
        return out

    def pad_pos(pos, target_len):
        if pos is None:
            return torch.ones((3, target_len), dtype=torch.long, device=device)
        if pos.dim() == 1:
            pos = pos.unsqueeze(0).repeat(3, 1)  # Expand [L] → [3, L] for MRoPE
        step_len = pos.size(-1)
        if step_len == target_len:
            return pos.to(device)
        out = torch.ones((3, target_len), dtype=pos.dtype, device=device)  # Pad with 1
        out[:, -step_len:] = pos.to(device)
        return out

    def pad_labels(x, target_len):
        if x is None:
            return torch.full((target_len,), -100, dtype=torch.long, device=device)
        step_len = x.size(-1)
        if step_len == target_len:
            return x.to(device)
        out = torch.full((target_len,), -100, dtype=x.dtype, device=device)
        out[-step_len:] = x.to(device)
        return out

    def pad_resp(x, target_len):
        if x is None:
            return torch.full((target_len,), pad_token_id, dtype=torch.long, device=device)
        step_len = x.size(-1)
        if step_len == target_len:
            return x.to(device)
        out = torch.full((target_len,), pad_token_id, dtype=x.dtype, device=device)
        out[-step_len:] = x.to(device)
        return out

    def pad_rmask(x, target_len):
        dtype = x.dtype if x is not None else torch.float32
        if x is None:
            return torch.zeros((target_len,), dtype=dtype, device=device)
        step_len = x.size(-1)
        if step_len == target_len:
            return x.to(device)
        out = torch.zeros((target_len,), dtype=dtype, device=device)
        out[-step_len:] = x.to(device)
        return out

    ids = torch.stack([pad_ids(step_item["input_ids"], max_step_length) for step_item in steps], dim=0)
    attn = torch.stack([pad_attn(step_item.get("attention_mask"), max_step_length) for step_item in steps], dim=0)
    pos3 = torch.stack([pad_pos(step_item.get("position_ids"), max_step_length) for step_item in steps], dim=0)
    labels = torch.stack([pad_labels(step_item.get("labels"), max_step_length) for step_item in steps], dim=0)
    resp = torch.stack([pad_resp(step_item.get("responses"), max_step_length) for step_item in steps], dim=0)
    rmask = torch.stack([pad_rmask(step_item.get("response_mask"), max_step_length) for step_item in steps], dim=0)

    tensors = {
        "input_ids": ids,
        "attention_mask": attn,
        "position_ids": pos3,
        "labels": labels,
        "responses": resp,
        "response_mask": rmask,
    }

    # Conditional non-tensor batching based on which key exists
    non_tensors = {}

    # Check first step to determine mode (check for obs_messages or multi_modal_inputs)
    if len(steps) > 0:
        if "obs_messages" in steps[0]:
            # NEW PATH: obs_messages present - store as numpy array (required for DataProto chunking)
            # dtype=object preserves nested List[Dict] structure without conversion
            obs_messages_list = [step_item.get("obs_messages", []) for step_item in steps]
            non_tensors["obs_messages"] = np.array(obs_messages_list, dtype=object)
        elif "multi_modal_inputs" in steps[0]:
            # OLD PATH: multi_modal_inputs (pixel_values) - batch normally
            multimodal_list = [step_item.get("multi_modal_inputs", {}) for step_item in steps]
            non_tensors["multi_modal_inputs"] = np.array(multimodal_list, dtype=object)
        # else: neither key present (valid for text-only tasks)

    return DataProto.from_dict(tensors=tensors, non_tensors=non_tensors)


def get_constant_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create a constant LR schedule with a linear warmup phase.

    Args:
        optimizer (Optimizer): Wrapped optimizer.
        num_warmup_steps (int): Number of steps to ramp up the LR from 0 to initial value.
        last_epoch (int, optional): The index of the last epoch when resuming training. Defaults to -1.

    Returns:
        LambdaLR: Scheduler that increases LR linearly during warmup, then holds it constant.
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1.0, num_warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
    initial lr set in the optimizer.
    
    Args:
        optimizer (Optimizer): The optimizer for which to schedule the learning rate.
        num_warmup_steps (int): The number of steps for the warmup phase.
        num_training_steps (int): The total number of training steps.
        min_lr_ratio (float, optional): The minimum lr ratio w.r.t the maximum. Defaults to 0.0.
        num_cycles (float, optional): The number of waves in the cosine schedule. Defaults to 0.5.
        last_epoch (int, optional): The index of the last epoch when resuming training. Defaults to -1.
    
    Returns:
        LambdaLR: Scheduler with the appropriate schedule.
    """
    min_lr_ratio = 0.0 if min_lr_ratio is None else min_lr_ratio
    assert min_lr_ratio >= 0 and min_lr_ratio <= 1.0
    coef = (1 - min_lr_ratio) * 0.5
    intercept = (1 + min_lr_ratio) * 0.5

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return min_lr_ratio + (1.0 - min_lr_ratio) * (float(current_step) / float(max(1, num_warmup_steps)))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        x = math.cos(math.pi * float(num_cycles) * 2.0 * progress)
        return max(min_lr_ratio, x * coef + intercept)

    return LambdaLR(optimizer, lr_lambda, last_epoch)


# https://github.com/meta-llama/llama-cookbook/blob/v0.0.5/src/llama_cookbook/policies/anyprecision_optimizer.py
class AnyPrecisionAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: List[torch.Tensor],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        use_kahan_summation: bool = True,
        momentum_dtype: torch.dtype = torch.bfloat16,
        variance_dtype: torch.dtype = torch.bfloat16,
        compensation_buffer_dtype: torch.dtype = torch.bfloat16,
    ):
        """
        Args:
                params (iterable): iterable of parameters to optimize or dicts defining parameter groups
                lr (float, optional): learning rate (default: 1e-3)
                betas (Tuple[float, float], optional): coefficients used for computing
                    running averages of gradient and its square (default: (0.9, 0.999))
                eps (float, optional): term added to the denominator to improve numerical stability (default: 1e-8)
                weight_decay (float, optional): weight decay coefficient (default: 1e-2)

                # Any Precision specific
                use_kahan_summation = creates auxiliary buffer to ensure high precision
                model param updates (default: False)
                momentum_dtype = dtype for momentum  (default: bfloat16)
                variance_dtype = dtype for uncentered variance (default: bfloat16)
                compensation_buffer_dtype  = dtype for Kahan summation buffer (default: bfloat16)

                # Usage
                This optimizer implements optimizer states, and Kahan summation
                for high precision updates, all in user controlled dtypes.
                Defaults are variance in BF16, Momentum in FP32.
                This can be run in FSDP mixed precision, amp, or full precision,
                depending on what training pipeline you wish to work with.

                Setting to use_kahan_summation = False, and changing momentum and
                variance dtypes to FP32, reverts this to a standard AdamW optimizer.

        """
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_kahan_summation": use_kahan_summation,
            "momentum_dtype": momentum_dtype,
            "variance_dtype": variance_dtype,
            "compensation_buffer_dtype": compensation_buffer_dtype,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """

        if closure is not None:
            with torch.enable_grad():
                closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            use_kahan_summation = group["use_kahan_summation"]

            momentum_dtype = group["momentum_dtype"]
            variance_dtype = group["variance_dtype"]
            compensation_buffer_dtype = group["compensation_buffer_dtype"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("AnyPrecisionAdamW does not support sparse gradients.")

                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0)

                    # momentum - EMA of gradient values
                    state["exp_avg"] = torch.zeros_like(p, dtype=momentum_dtype)

                    # variance uncentered - EMA of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=variance_dtype)

                    # optional Kahan summation - accumulated error tracker
                    if use_kahan_summation:
                        state["compensation"] = torch.zeros_like(p, dtype=compensation_buffer_dtype)

                # Main processing
                # update the steps for each param group update
                state["step"] += 1
                step = state["step"]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                grad = p.grad

                if weight_decay:  # weight decay, AdamW style
                    p.data.mul_(1 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)  # update momentum
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # update uncentered variance

                bias_correction1 = 1 - beta1**step  # adjust using bias1
                step_size = lr / bias_correction1

                denom_correction = (1 - beta2**step) ** 0.5  # adjust using bias2 and avoids math import
                centered_variance = (exp_avg_sq.sqrt() / denom_correction).add_(eps, alpha=1)

                if use_kahan_summation:  # lr update to compensation
                    compensation = state["compensation"]
                    compensation.addcdiv_(exp_avg, centered_variance, value=-step_size)

                    # update weights with compensation (Kahan summation)
                    # save error back to compensation for next iteration
                    temp_buffer = p.detach().clone()
                    p.data.add_(compensation)
                    compensation.add_(temp_buffer.sub_(p.data))
                else:  # usual AdamW updates
                    p.data.addcdiv_(exp_avg, centered_variance, value=-step_size)
