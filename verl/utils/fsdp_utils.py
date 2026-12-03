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

import gc
from collections import defaultdict
from functools import partial
from typing import Callable, Union

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._runtime_utils import _lazy_init
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.device_mesh import DeviceMesh
from torch.optim import Optimizer
from transformers import PreTrainedModel
from transformers.trainer_pt_utils import get_module_class_from_name
from contextlib import contextmanager, nullcontext
from packaging import version


def get_init_weight_context_manager(use_meta_tensor=True, mesh: DeviceMesh = None):
    """Get initialization context manager for FSDP model creation.
    
    This function determines whether to use meta tensors or CPU tensors
    for model initialization based on the rank and configuration.
    
    Args:
        use_meta_tensor: Whether to use meta tensors for initialization
        mesh: Optional device mesh for multi-dimensional parallelism
        
    Returns:
        Context manager for weight initialization
    """
    from accelerate import init_empty_weights
    
    cpu_init_weights = lambda: torch.device("cpu")
    if use_meta_tensor:
        if mesh is None:
            init_context = init_empty_weights if torch.distributed.get_rank() != 0 else cpu_init_weights
        else:
            init_context = init_empty_weights if mesh.get_coordinate()[-1] != 0 else cpu_init_weights
    else:
        init_context = cpu_init_weights
    return init_context


def get_init_fn(model: nn.Module, device: Union[str, torch.device]) -> Callable[[nn.Module], None]:
    param_occurrence = defaultdict(int)
    for _, param in model.named_parameters(remove_duplicate=False):
        param_occurrence[param] += 1

    duplicated_params = {param for param in param_occurrence.keys() if param_occurrence[param] > 1}
    materialized_params = {}

    def init_fn(module: nn.Module):
        for name, param in module.named_parameters(recurse=False):
            if param in duplicated_params:
                module._parameters[name] = materialized_params.setdefault(
                    param, nn.Parameter(torch.empty_like(param.data, device=device), requires_grad=param.requires_grad)
                )
            else:
                module._parameters[name] = nn.Parameter(
                    torch.empty_like(param.data, device=device), requires_grad=param.requires_grad
                )

    return init_fn


def get_fsdp_wrap_policy(model: PreTrainedModel):
    """Get FSDP wrap policy for the model.

    Args:
        module: The module to get wrap policy for
    """
    transformer_cls_to_wrap = set()
    for module in model._no_split_modules:
        transformer_cls = get_module_class_from_name(model, module)
        if transformer_cls is None:
            raise Exception(f"Cannot find {module} in pretrained model.")
        else:
            transformer_cls_to_wrap.add(transformer_cls)

    return partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_cls_to_wrap)


@torch.no_grad()
def offload_fsdp_model(model: FSDP, empty_cache: bool = True):
    # lazy init FSDP model
    _lazy_init(model, model)
    assert model._is_root, "Only support root model offloading to CPU"
    for handle in model._all_handles:
        if handle._offload_params:
            continue

        flat_param = handle.flat_param
        assert (
            flat_param.data.data_ptr() == flat_param._local_shard.data_ptr()
            and id(flat_param.data) != id(flat_param._local_shard)
            and flat_param.data.size() == flat_param._local_shard.size()
        )
        handle.flat_param_to("cpu", non_blocking=True)
        # the following still keeps id(._local_shard) != id(.data)
        flat_param._local_shard = flat_param.data
        assert id(flat_param._local_shard) != id(flat_param.data)

    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp_model(model: FSDP, empty_cache: bool = True):
    # lazy init FSDP model
    _lazy_init(model, model)
    assert model._is_root, "Only support root model loading to GPU"
    for handle in model._all_handles:
        if handle._offload_params:
            continue

        flat_param = handle.flat_param
        handle.flat_param_to("cuda", non_blocking=True)
        # the following still keeps id(._local_shard) != id(.data)
        flat_param._local_shard = flat_param.data

    if empty_cache:
        gc.collect()


@torch.no_grad()
def offload_fsdp_optimizer(optimizer: Optimizer, empty_cache: bool = True):
    if not optimizer.state:
        return

    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)

    if empty_cache:
        torch.cuda.empty_cache()


@torch.no_grad()
def load_fsdp_optimizer(optimizer: Optimizer, empty_cache: bool = True):
    if not optimizer.state:
        return

    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cuda", non_blocking=True)

    if empty_cache:
        gc.collect()


# ============= New functions for FSDP checkpoint merging fix =============

def fsdp_version(model):
    """Check FSDP version of the model.
    
    Returns:
        1 for FSDP v1, 0 for non-FSDP models
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    
    if isinstance(model, FSDP):
        return 1
    
    # Verl-GUI currently only uses FSDP v1
    return 0


def get_fsdp_state_ctx(model, state_type, state_cfg, optim_cfg):
    """Get FSDP state dict context manager.
    
    Args:
        model: FSDP model
        state_type: Type of state dict (FULL_STATE_DICT or SHARDED_STATE_DICT)
        state_cfg: State dict configuration
        optim_cfg: Optimizer configuration
        
    Returns:
        Context manager for FSDP state dict operations
    """
    if fsdp_version(model) == 1:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        return FSDP.state_dict_type(model, state_type, state_cfg, optim_cfg)
    else:
        return nullcontext()


def get_fsdp_full_state_dict(model: torch.nn.Module, offload_to_cpu: bool = True, rank0_only: bool = True):
    """
    Get the full state dict from an FSDP model.
    
    This function correctly handles FSDP sharded parameters and merges them
    into a complete state dict, properly handling both replicated and sharded
    parameters. This solves the L2 distance issue caused by incorrect manual merging.
    
    Args:
        model: FSDP model to get state dict from
        offload_to_cpu: Whether to offload the state dict to CPU
        rank0_only: Whether to only get state dict on rank 0
        
    Returns:
        Complete state dict (empty dict on non-rank0 if rank0_only=True)
    """
    if fsdp_version(model) == 1:
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
        import warnings
        
        state_dict_config = FullStateDictConfig(offload_to_cpu=offload_to_cpu, rank0_only=rank0_only)
        
        # Suppress the FSDP deprecation warning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="FSDP.state_dict_type", category=FutureWarning)
            with get_fsdp_state_ctx(
                model, state_type=StateDictType.FULL_STATE_DICT, state_cfg=state_dict_config, optim_cfg=None
            ):
                state_dict = model.state_dict()
        return state_dict
    else:
        # For non-FSDP models, return regular state dict
        import torch.distributed as dist
        if rank0_only and dist.is_initialized() and dist.get_rank() != 0:
            return {}
        return model.state_dict()


# Backward compatibility: new API names that call old functions
@torch.no_grad()
def offload_fsdp_model_to_cpu(model: FSDP, empty_cache: bool = True):
    """New API name for offload_fsdp_model. Internally calls the old function for compatibility."""
    return offload_fsdp_model(model, empty_cache)


@torch.no_grad()
def load_fsdp_model_to_gpu(model: FSDP, empty_cache: bool = True):
    """New API name for load_fsdp_model. Internally calls the old function for compatibility."""
    return load_fsdp_model(model, empty_cache)

# ============= End of new functions =============
