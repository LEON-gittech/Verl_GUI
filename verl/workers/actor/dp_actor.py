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
Implement Actor
"""

import os
import logging
from collections import defaultdict
from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import math
import time
import base64
import io

import torch
import torch.distributed as dist
from ray.experimental.tqdm_ray import tqdm
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from PIL import Image
from qwen_vl_utils import process_vision_info
from tensordict import TensorDict

from ...protocol import DataProto
from ...trainer import core_algos
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from ...utils.ulysses import gather_outputs_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from ...utils.gradient_monitor import GradientMonitor
from ...utils.tokenizer import get_processor
from .base import BasePPOActor
from .config import ActorConfig


try:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except ImportError:
    pass


__all__ = ["DataParallelPPOActor"]


class DataParallelPPOActor(BasePPOActor):
    def __init__(
        self,
        config: ActorConfig,
        actor_module: nn.Module,
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        """
        When optimizer is None, it is Reference Policy
        """
        super().__init__(config)
        self.rank = int(os.getenv("RANK", "0"))
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        model_config = getattr(actor_module, "config", None)
        self.pad_token_id = getattr(model_config, "pad_token_id", 0) if model_config is not None else 0

        # Get use_fused_kernels from model config if available
        self.use_fused_kernels = False
        if hasattr(config, 'model') and hasattr(config.model, 'use_fused_kernels'):
            self.use_fused_kernels = config.model.use_fused_kernels
            if self.rank in (0, 2):
                role = "Ref" if actor_optimizer is None else "Actor"
                print(f"[rank{self.rank}] {role} use_fused_kernels={self.use_fused_kernels}")

        if config.use_torch_compile:
            self.log_probs_from_logits = torch.compile(VF.log_probs_from_logits, dynamic=True)
        else:
            self.log_probs_from_logits = VF.log_probs_from_logits

        # Initialize gradient monitor
        self.gradient_monitor = GradientMonitor(
            module=actor_module,
            save_dir=os.path.join("gradient_analysis", "actor"),
            enable_detailed_analysis=True,
            anomaly_threshold=100.0,
            track_top_k_params=20,
            verbose=(self.rank == 0)  # Only verbose on rank 0
        )
        self.update_step_count = 0

        # No L2 distance tracking

        # No initial parameter saving

        # Initialize processor for obs_messages reconstruction (NEW PATH)
        self.processor = None
        if getattr(config, 'use_obs_messages_reconstruction', False):
            model_path = config.model.model_path
            self.processor = get_processor(
                model_path,
                trust_remote_code=True,
            )
            if self.rank == 0:
                logging.info(f"Initialized processor for obs_messages reconstruction: {model_path}")

    def _forward_micro_batch(self, micro_batch: Dict[str, torch.Tensor], temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            log_probs: # (bs, response_len)
            entropy: # (bs, response_len) - per-token entropy (positive values)
        """
        # Move micro_batch tensors to GPU if not already there
        # This enables per-micro-batch GPU moves for reconstruction mode
        device = torch.cuda.current_device()
        if not micro_batch["input_ids"].device.type == 'cuda':
            print(f"_forward_micro_batch: input is on cpu, move to gpu")
            for key, value in micro_batch.items():
                if isinstance(value, torch.Tensor) and value.device.type != 'cuda':
                    micro_batch[key] = value.to(device)
                elif key == "multi_modal_inputs" and isinstance(value, (list, np.ndarray)):
                    # Handle multi_modal_inputs (list of dicts with tensors)
                    for i, item in enumerate(value):
                        if isinstance(item, dict):
                            for sub_key, sub_value in item.items():
                                if isinstance(sub_value, torch.Tensor) and sub_value.device.type != 'cuda':
                                    value[i][sub_key] = sub_value.to(device)

        input_ids = micro_batch["input_ids"]
        batch_size, seqlen = input_ids.shape
        attention_mask = micro_batch["attention_mask"]
        position_ids = micro_batch["position_ids"]

        if position_ids.dim() == 3:  # qwen2vl mrope
            position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0
                )

        if self.config.padding_free:
            input_ids_rmpad, indices, *_ = unpad_input(
                input_ids.unsqueeze(-1), attention_mask
            )  # input_ids_rmpad (total_nnz, ...)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            # unpad the position_ids to align the rotary
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            # for compute the log_prob
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

            # pad and slice the inputs if sp > 1
            if self.config.ulysses_sequence_parallel_size > 1:
                is_vlm_model = "multi_modal_inputs" in micro_batch.keys()
                if is_vlm_model:
                    # vlm model's inputs will be sliced after embedding
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.config.ulysses_sequence_parallel_size,
                    )
                else:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad,
                        position_ids_rmpad=position_ids_rmpad,
                        sp_size=self.config.ulysses_sequence_parallel_size,
                    )
                input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                    input_ids_rmpad_rolled, None, self.config.ulysses_sequence_parallel_size
                )

            input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

            # only pass input_ids and position_ids to enable flash_attn_varlen
            extra_args = {}
            if self.use_fused_kernels:
                extra_args["temperature"] = temperature
                extra_args["return_dict"] = True

            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
                **extra_args,
            )  # prevent model thinks we are generating

            if self.use_fused_kernels:
                log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                entropy = output.entropy.squeeze(0)  # (total_nnz,)
            else:
                logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                logits_rmpad.div_(temperature)
                # ((total_nnz / sp) + pad)
                log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)
                # Compute entropy manually: H = -Σ p(x) * log(p(x))
                probs = torch.softmax(logits_rmpad, dim=-1)
                log_probs_dist = torch.log_softmax(logits_rmpad, dim=-1)
                entropy = -torch.sum(probs * log_probs_dist, dim=-1)  # (total_nnz,)

            # gather log_prob and entropy if sp > 1
            if self.config.ulysses_sequence_parallel_size > 1:
                # gather and unpad for the ulysses sp
                log_probs = gather_outputs_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                entropy = gather_outputs_and_unpad(entropy, gather_dim=0, unpad_dim=0, padding_size=pad_size)

            # pad back to (bsz, seqlen)
            full_log_probs = pad_input(
                hidden_states=log_probs.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            full_entropy = pad_input(
                hidden_states=entropy.unsqueeze(-1), indices=indices, batch=batch_size, seqlen=seqlen
            )
            # Return full-length per-position log-probs (next-token), alignment handled by masks downstream
            log_probs = full_log_probs.squeeze(-1)
            entropy = full_entropy.squeeze(-1)
        else:
            print(f"Entering non-padding free mode")
            extra_args = {}
            if self.use_fused_kernels:
                extra_args["temperature"] = temperature
                extra_args["return_dict"] = True

            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **multi_modal_inputs,
                use_cache=False,
                **extra_args,
            )

            if self.use_fused_kernels:
                log_probs = output.log_probs  # (bsz, seqlen)
                entropy = output.entropy  # (bsz, seqlen)
            else:
                logits: torch.Tensor = output.logits  # (bsz, seqlen, vocab)
                logits.div_(temperature)
                # Use next-token labels across full sequence for per-position log-probs
                labels_next = torch.roll(input_ids, shifts=-1, dims=1)
                log_probs = self.log_probs_from_logits(logits, labels_next)  # (bsz, seqlen)
                # Compute entropy manually: H = -Σ p(x) * log(p(x))
                probs = torch.softmax(logits, dim=-1)
                log_probs_dist = torch.log_softmax(logits, dim=-1)
                entropy = -torch.sum(probs * log_probs_dist, dim=-1)  # (bsz, seqlen)

        return log_probs, entropy

    def _log_ratio_and_advantage_stats(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> None:
        """Log ratio and advantage statistics for debugging (disabled to reduce noise)."""
        pass

    def _log_gradient_analysis(
        self,
        pg_loss: torch.Tensor,
        ppo_kl: torch.Tensor,
        entropy_loss: torch.Tensor,
        batch_size: int,
        response_length: int,
        temperature: float,
    ) -> Dict[str, Any]:
        """Log gradient analysis; returns optional grad metrics for non-FSDP path."""
        grad_metrics: Dict[str, Any] = {}
        if self.rank == 0:
            if isinstance(self.actor_module, FSDP):
                param_grad_norms = {}
                for name, param in self.actor_module.named_parameters():
                    if param.grad is not None:
                        param_grad_norms[name] = torch.norm(param.grad.detach(), 2).item()
                try:
                    print(f"\nGradient analysis (Global Step {self.update_step_count}):")
                    print(f"  Policy Loss: {pg_loss.item():.6f}")
                    print(f"  PPO KL: {ppo_kl.detach().item():.6f}")
                    print(f"  Entropy Loss: {entropy_loss.detach().item():.6f}")
                except Exception:
                    pass
                if param_grad_norms:
                    sorted_params = sorted(param_grad_norms.items(), key=lambda x: x[1], reverse=True)
                    print("\nTop 5 parameters by local gradient norm (FSDP shards):")
                    for i, (name, norm) in enumerate(sorted_params[:5]):
                        short_name = name.replace("_fsdp_wrapped_module.", "")
                        print(f"  {i+1}. {short_name}: local_grad_norm={norm:.6f}")
            else:
                gradient_analysis = self.gradient_monitor.analyze_gradients(
                    loss=pg_loss,
                    step=self.update_step_count,
                    metadata={
                        "batch_size": batch_size,
                        "response_length": response_length,
                        "temperature": temperature,
                        "kl_loss": 0,
                        "entropy_loss": entropy_loss.detach().item(),
                        "ppo_kl": ppo_kl.detach().item(),
                    }
                )
                if gradient_analysis:
                    grad_metrics = {
                        "actor/grad_total_norm": gradient_analysis["gradient_stats"]["total_norm"],
                        "actor/grad_mean_norm": gradient_analysis["gradient_stats"]["mean_norm"],
                        "actor/grad_max_norm": gradient_analysis["gradient_stats"]["max_norm"],
                        "actor/grad_percentile_99": gradient_analysis["gradient_stats"]["percentile_99"],
                        "actor/grad_health_status": 1.0 if gradient_analysis["gradient_health"]["status"] == "healthy" else 0.0,
                    }
        return grad_metrics

    def _ppo_train_one_epoch(
        self,
        data: DataProto,
        temperature: float,
        call_optimizer_step: bool = True,
        loss_coef: float = 1.0,
        progress_bar_desc: str = "Update policy",
        metric_namespace: str = ""
    ) -> Dict[str, List[Any]]:
        """
        Train one epoch of PPO (single pass through all micro-batches).

        This method uses _process_micro_batch for the core forward/backward logic,
        ensuring LUFFY mode and other features are handled consistently.

        Used by:
        - update_policy() (with optimizer step per micro-batch, loss_coef=1.0)
        - update_policy_with_obs_messages() (with optimizer step per micro-batch, loss_coef=1.0)
        - update_policy_with_sft() (without optimizer step, loss_coef=ppo_loss_coef)

        Args:
            data: Training data
            temperature: Sampling temperature
            call_optimizer_step: If True, call optimizer step after each micro-batch.
                                If False, only accumulate gradients (caller handles optimizer step).
            loss_coef: Loss coefficient for weighting (default 1.0, used in dual-loop for ppo_loss_coef)
            progress_bar_desc: Description for progress bar
            metric_namespace: Optional namespace prefix for metrics (e.g., "sft" -> "sft/actor/...")

        Returns:
            metrics: Dict of lists with training metrics
        """
        ns = f"{metric_namespace}/" if metric_namespace else ""
        metrics = defaultdict(list)
        total_samples = data.batch["input_ids"].size(0)

        step_micro_batches = data.split(self.config.micro_batch_size_per_device_for_update)
        if self.rank == 0:
            step_micro_batches = tqdm(step_micro_batches, desc=progress_bar_desc, position=3)

        last_grad_norm = None

        for step_mb in step_micro_batches:
            # Use _process_micro_batch for forward/backward (includes LUFFY mode)
            batch_metrics = self._process_micro_batch(
                micro_batch=step_mb,
                temperature=temperature,
                loss_coef=loss_coef,
                total_samples=total_samples,
                metric_namespace=metric_namespace
            )
            append_to_dict(metrics, batch_metrics)

            # Optimizer step (per micro-batch for regular step-GRPO)
            if call_optimizer_step:
                last_grad_norm, _ = self._optimizer_step(log_grad_stats=True, step_label=progress_bar_desc)

        # Add only the last grad norm to metrics
        if last_grad_norm is not None:
            metrics[f"{ns}actor/grad_norm"].append(last_grad_norm.detach().item())

        return metrics

    def _sft_train_one_epoch(
        self,
        sft_data: DataProto,
        temperature: float,
        sft_loss_coef: float,
        total_samples: int,
        progress_bar_desc: str = "SFT Update"
    ) -> Tuple[Dict[str, List[Any]], Optional[Dict[str, List[float]]]]:
        """
        Train one epoch of SFT (single pass through all micro-batches).

        This method extracts the common SFT training logic used by:
        - update_policy_with_sft() (gradient accumulation, no optimizer step)
        - update_policy_sft_only() (gradient accumulation, no optimizer step)

        Note: This method does NOT call optimizer step - caller must handle it.

        Args:
            sft_data: SFT training data
            temperature: Sampling temperature
            sft_loss_coef: Weight for SFT loss
            total_samples: Total number of samples (for correct gradient weighting)
            progress_bar_desc: Description for progress bar

        Returns:
            (metrics, accumulated_metrics_for_logging):
                - metrics: Dict of lists with SFT metrics (per micro-batch)
                - accumulated_metrics_for_logging: Dict of lists for final averaging (rank 0 only)
        """
        metrics = defaultdict(list)

        # Accumulate SFT metrics for averaging (rank 0 only)
        accumulated_metrics = defaultdict(list) if self.rank == 0 else None

        sft_micro_batches = sft_data.split(self.config.micro_batch_size_per_device_for_update)

        if self.rank == 0:
            sft_micro_batches = tqdm(sft_micro_batches, desc=progress_bar_desc, position=3)

        for sft_mb in sft_micro_batches:
            sft_inputs = {**sft_mb.batch, **sft_mb.non_tensor_batch}
            sft_batch_size = sft_inputs["input_ids"].size(0)

            # Compute SFT loss
            sft_loss, sft_metrics_batch = self._compute_sft_loss(sft_inputs, temperature=temperature)

            # Correct gradient accumulation: weight by sft_batch_size / total_samples
            loss = sft_loss * sft_loss_coef * (sft_batch_size / total_samples)
            loss.backward()

            # Accumulate metrics (rank 0 only)
            if accumulated_metrics is not None:
                accumulated_metrics["sft_loss"].append(sft_loss.detach().cpu().item())
                accumulated_metrics["sft_perplexity"].append(sft_metrics_batch["sft_perplexity"])
                accumulated_metrics["sft_num_valid_tokens"].append(sft_metrics_batch["sft_num_valid_tokens"])

            # Collect SFT metrics
            sft_batch_metrics = {
                "actor/sft_loss": sft_loss.detach().item(),
                "actor/sft_num_valid_tokens": sft_metrics_batch["sft_num_valid_tokens"],
                "actor/sft_perplexity": sft_metrics_batch["sft_perplexity"],
            }
            append_to_dict(metrics, sft_batch_metrics)

        return metrics, accumulated_metrics

    def _optimizer_step(
        self,
        log_grad_stats: bool = False,
        step_label: str = ""
    ) -> Tuple[torch.Tensor, Optional[Dict[str, float]]]:
        """
        Optimizer step with optional per-parameter grad norm tracking.

        This is the single source of truth for optimizer stepping, shared by all update methods.

        Args:
            log_grad_stats: If True, track and log per-parameter grad norms (rank 0 only)
            step_label: Optional label for logging (e.g., "multi-task", "epoch-0")

        Returns:
            grad_norm: Global gradient norm (before clipping)
            grad_stats: Dict of per-parameter grad norms (rank 0 only, None otherwise)
        """
        grad_stats = None

        # Track per-parameter grad norms BEFORE clipping (rank 0 only, FSDP only)
        if log_grad_stats and self.rank == 0 and isinstance(self.actor_module, FSDP):
            grad_stats = {}
            for name, param in self.actor_module.named_parameters():
                if param.grad is not None:
                    grad_stats[name] = torch.norm(param.grad.detach(), 2).cpu().item()

        # Clip gradients and get global norm
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(self.config.max_grad_norm)
        else:
            grad_norm = nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.max_grad_norm)

        # Step or skip if NaN/Inf
        if not torch.isfinite(grad_norm):
            logging.error(f"[rank{self.rank}] ERROR: Gradient norm is NaN/Inf! Skipping update.")
        else:
            self.actor_optimizer.step()

        self.actor_optimizer.zero_grad()

        # Log top grad norms (rank 0 only) - use debug level to reduce noise
        if grad_stats and self.rank == 0:
            sorted_params = sorted(grad_stats.items(), key=lambda x: x[1], reverse=True)[:5]
            label = f"[{step_label}] " if step_label else ""
            logging.debug(f"{label}Top 5 grad norms: {[(n.split('.')[-1], f'{v:.4f}') for n, v in sorted_params]}")

        return grad_norm, grad_stats

    def _process_micro_batch(
        self,
        micro_batch: DataProto,
        temperature: float,
        loss_coef: float,
        total_samples: int,
        metric_namespace: str = ""
    ) -> Dict[str, Any]:
        """
        Process a single micro-batch: forward → LUFFY (optional) → loss → backward.

        This is the single source of truth for micro-batch processing, shared by
        `_ppo_train_one_epoch`.

        Args:
            micro_batch: Single micro-batch DataProto
            temperature: Sampling temperature
            loss_coef: Loss coefficient for weighting this task
            total_samples: Total samples in the task batch (for gradient scaling)
            metric_namespace: Optional namespace prefix for metrics

        Returns:
            Dict with metrics for this micro-batch
        """
        ns = f"{metric_namespace}/" if metric_namespace else ""
        step_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
        batch_size = step_inputs["input_ids"].size(0)

        log_probs, entropy_per_token = self._forward_micro_batch(step_inputs, temperature=temperature)
        if log_probs.size(1) > 0:
            log_probs = log_probs[:, :-1]
            entropy_per_token = entropy_per_token[:, :-1]
        old_log_probs_mb = step_inputs["old_log_probs"]
        if old_log_probs_mb.size(1) > 0:
            old_log_probs_mb = old_log_probs_mb[:, :-1]

        response_mask = step_inputs["response_mask"][:, 1:]
        advantages = step_inputs["advantages"]
        if advantages.size(1) > 0:
            advantages = advantages[:, 1:]

        # LUFFY mode: Apply policy shaping to off-policy traces
        # Use is_expert_step (per-sample boolean array) - propagated from trace-level is_expert_trace
        # to step-level during flatten (each step inherits its parent trace's expert flag)
        is_expert_step = step_inputs.get("is_expert_step", None)
        off_policy_mask = None  # Will be set if LUFFY mode is active

        if hasattr(self.config, 'luffy_mode') and self.config.luffy_mode and is_expert_step is not None and is_expert_step.any():
            gamma = getattr(self.config, 'luffy_gamma', 0.1)
            # Convert boolean array to tensor mask (copy to ensure writable)
            is_off_policy = torch.from_numpy(is_expert_step.copy()).to(old_log_probs_mb.device)

            # Apply policy shaping to off-policy traces: f(x) = x/(x+γ)
            # Set π_φ = 1 (exp(0) = 1) for off-policy traces
            old_log_probs_mb[is_off_policy] = 0.0

            # Apply policy shaping: shaped_p = p_new / (p_new + gamma)
            p_new = torch.exp(log_probs[is_off_policy])
            shaped_p = p_new / (p_new + gamma)
            log_probs[is_off_policy] = torch.log(shaped_p)

            # Create off_policy_mask for skipping PPO clipping
            # Shape: (batch_size, seq_len) - True for off-policy samples
            off_policy_mask = is_off_policy.unsqueeze(1).expand_as(response_mask)

            num_off_policy = is_off_policy.sum().item()
            logging.debug(f"[LUFFY] Applied policy shaping (γ={gamma}) to {num_off_policy} off-policy traces (clipping disabled)")

        # Compute entropy and policy loss
        entropy = VF.masked_mean(entropy_per_token, response_mask)
        entropy_loss = -entropy
        pg_loss, pg_clipfrac_higher, pg_clipfrac_lower, ppo_kl = core_algos.compute_policy_loss(
            old_log_probs=old_log_probs_mb,
            log_probs=log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio_low=self.config.clip_ratio_low,
            clip_ratio_high=self.config.clip_ratio_high,
            clip_ratio_dual=self.config.clip_ratio_dual,
            reduction="token",
            group_index=None,
            off_policy_mask=off_policy_mask,  # LUFFY: skip clipping for off-policy samples
        )

        # Add entropy bonus when entropy_coeff is non-zero
        # Formula (aligned with upstream verl): policy_loss = pg_loss - entropy * entropy_coeff
        # Note: entropy (not entropy_loss) is positive, so subtracting encourages higher entropy
        # Positive entropy_coeff encourages higher entropy (more exploration)
        entropy_coeff = getattr(self.config, 'entropy_coeff', 0.0)
        if entropy_coeff != 0:
            # Use entropy directly (positive), not entropy_loss (negative)
            policy_loss = pg_loss - entropy * entropy_coeff
        else:
            policy_loss = pg_loss

        # Gradient accumulation with loss coefficient
        loss = policy_loss * loss_coef * (batch_size / total_samples)
        loss.backward()

        return {
            f"{ns}actor/pg_loss": pg_loss.detach().item(),
            f"{ns}actor/policy_loss": policy_loss.detach().item(),
            f"{ns}actor/pg_clipfrac_higher": pg_clipfrac_higher.detach().item(),
            f"{ns}actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
            f"{ns}actor/entropy": entropy.detach().item(),
            f"{ns}actor/entropy_loss": entropy_loss.detach().item(),
            f"{ns}actor/entropy_coeff": entropy_coeff,
            f"{ns}actor/ppo_kl": ppo_kl.detach().item(),
        }

    def _monitor_gradients(
        self,
        pg_loss: torch.Tensor,
        ppo_kl: torch.Tensor,
        entropy_loss: torch.Tensor,
        inputs_dict: Dict[str, torch.Tensor],
        response_length: int,
        temperature: float,
        epoch: Optional[int] = None,
    ) -> Optional[Dict[str, float]]:
        grad_metrics: Optional[Dict[str, float]] = None
        if self.rank == 0:
            if isinstance(self.actor_module, FSDP):
                param_grad_norms = {}
                for name, param in self.actor_module.named_parameters():
                    if param.grad is not None:
                        param_grad_norms[name] = torch.norm(param.grad.detach(), 2).item()
                print(f"\nGradient analysis (Epoch {epoch}, Global Step {self.update_step_count}):")
                try:
                    print(f"  Policy Loss: {pg_loss.item():.6f}")
                except Exception:
                    print(f"  Policy Loss: {pg_loss}")
                print(f"  PPO KL: {ppo_kl.detach().item():.6f}")
                print(f"  Entropy Loss: {entropy_loss.detach().item():.6f}")
                if param_grad_norms:
                    sorted_params = sorted(param_grad_norms.items(), key=lambda x: x[1], reverse=True)
                    print("\nTop 5 parameters by local gradient norm (FSDP shards):")
                    for i, (name, norm) in enumerate(sorted_params[:5]):
                        short_name = name.replace("_fsdp_wrapped_module.", "")
                        print(f"  {i+1}. {short_name}: local_grad_norm={norm:.6f}")
            else:
                gradient_analysis = self.gradient_monitor.analyze_gradients(
                    loss=pg_loss,
                    step=self.update_step_count,
                    metadata={
                        "epoch": epoch,
                        "batch_size": inputs_dict["input_ids"].shape[0],
                        "response_length": response_length,
                        "temperature": temperature,
                        "kl_loss": 0,
                        "entropy_loss": entropy_loss.detach().item(),
                        "ppo_kl": ppo_kl.detach().item(),
                    }
                )
                if gradient_analysis:
                    grad_metrics = {
                        "actor/grad_total_norm": gradient_analysis["gradient_stats"]["total_norm"],
                        "actor/grad_mean_norm": gradient_analysis["gradient_stats"]["mean_norm"],
                        "actor/grad_max_norm": gradient_analysis["gradient_stats"]["max_norm"],
                        "actor/grad_percentile_99": gradient_analysis["gradient_stats"]["percentile_99"],
                        "actor/grad_health_status": 1.0 if gradient_analysis["gradient_health"]["status"] == "healthy" else 0.0,
                    }
        return grad_metrics

    @torch.no_grad()
    def compute_log_prob(self, data: DataProto) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the log probability and entropy of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (log_prob tensor, entropy tensor)
        """

        self.actor_module.eval()
        temperature = data.meta_info["temperature"]
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if "multi_modal_inputs" in data.non_tensor_batch.keys():
            non_tensor_select_keys = ["multi_modal_inputs"]
        else:
            non_tensor_select_keys = []
        # Pass uid for group-aware GRPO reduction when available
        if "uid" in data.non_tensor_batch.keys():
            non_tensor_select_keys.append("uid")
        micro_batches = data.select(select_keys, non_tensor_select_keys).split(
            self.config.micro_batch_size_per_device_for_experience
        )
        log_probs_lst = []
        entropy_lst = []
        if self.rank == 0:
            micro_batches = tqdm(micro_batches, desc="Compute log probs", position=2)
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            log_probs, entropy = self._forward_micro_batch(model_inputs, temperature=temperature)
            log_probs_lst.append(log_probs)
            entropy_lst.append(entropy)
        return torch.concat(log_probs_lst, dim=0), torch.concat(entropy_lst, dim=0)

    def update_policy(self, data: DataProto) -> Dict[str, Any]:
        self.actor_module.train()

        # Reset batch step counter to show correct step within this batch
        batch_step_count = 0

        temperature = data.meta_info["temperature"]
        # Determine advantage estimator strictly from runtime meta; default to "gae" for legacy
        adv_estimator = data.meta_info.get("adv_estimator", "gae")

        metrics = defaultdict(list)

        # Use general PPO training loop (works for all advantage estimators)
        total_samples = data.batch["input_ids"].size(0)

        if self.rank == 0:
            print(f"update_policy: processing {total_samples} samples")

        for _ in range(self.config.ppo_epochs):
            epoch_metrics = self._ppo_train_one_epoch(
                data=data,
                temperature=temperature,
                call_optimizer_step=True,
                loss_coef=1.0,
                progress_bar_desc=f"Update policy ({adv_estimator})"
            )
            append_to_dict(metrics, epoch_metrics)
            self.update_step_count += 1

        return metrics

    def update_policy_with_sft(self, ppo_data: DataProto, sft_data: DataProto) -> Dict[str, Any]:
        """
        Dual-loop update with both PPO and SFT data.

        Loop 1: PPO updates with gradient accumulation
        Loop 2: SFT updates with gradient accumulation (adds to accumulated gradients)
        Single optimizer.step() after both loops

        Supports obs_messages reconstruction for both PPO and SFT data.

        Args:
            ppo_data: DataProto for PPO update (agent trajectories, may contain obs_messages)
            sft_data: DataProto for SFT update (expert trajectories, may contain obs_messages)

        Returns:
            Combined metrics from both updates
        """
        self.actor_module.train()

        temperature = ppo_data.meta_info["temperature"]
        adv_estimator = ppo_data.meta_info.get("adv_estimator", "gae")

        metrics = defaultdict(list)

        # Get SFT loss coefficients from config
        sft_loss_coef = getattr(self.config, 'sft_loss_coef', 1.0)
        ppo_loss_coef = getattr(self.config, 'ppo_loss_coef', 1.0)

        if self.rank == 0:
            logging.info(f"Dual-loop update: PPO coef={ppo_loss_coef}, SFT coef={sft_loss_coef}")

        # Track if we performed worker reconstruction (needed for old_log_probs computation)
        ppo_had_obs_messages = "obs_messages" in ppo_data.non_tensor_batch

        # ======== BLOCK 0: Reconstruct multi_modal_inputs from obs_messages for PPO data (if present) ========
        ppo_data = self._reconstruct_data_if_needed(ppo_data, data_name="Dual-loop PPO")

        # ======== BLOCK 1: Reconstruct multi_modal_inputs from obs_messages for SFT data (if present) ========
        sft_data = self._reconstruct_data_if_needed(sft_data, data_name="Dual-loop SFT")

        # Move data to GPU after reconstruction (if any)
        sft_data = sft_data.to(torch.cuda.current_device())
        ppo_data = ppo_data.to(torch.cuda.current_device())

        # ======== BLOCK 2: Compute old_log_probs and entropy for PPO data if needed (worker reconstruction mode) ========
        # In worker reconstruction mode, old_log_probs are not computed centrally,
        # so we need to compute them here after reconstruction.
        # This aligns with update_policy_with_obs_messages behavior.
        old_log_probs_for_return = None  # Save for returning to trainer
        entropy_for_return = None  # Save entropy for dynamic hashmap with lowest_entropy strategy

        if ppo_had_obs_messages and "old_log_probs" not in ppo_data.batch:
            if self.rank == 0:
                logging.info(f"[Dual-loop] Worker reconstruction mode detected, computing old_log_probs for PPO data")

            ppo_data = self._compute_old_log_probs_for_data(ppo_data, data_name="Dual-loop PPO")

            # Save old_log_probs and entropy for return to trainer (needed for metrics computation and hashmap)
            old_log_probs_for_return = ppo_data.batch["old_log_probs"].clone()
            if "entropy" in ppo_data.batch:
                entropy_for_return = ppo_data.batch["entropy"].clone()

            # Reset model state after old_log_probs computation
            self.actor_module.train()

            # Triple CUDA cache clear for aggressive cleanup before training loop
            # Critical to free all activation memory from old_log_probs computation
            torch.cuda.empty_cache()
            torch.cuda.empty_cache()
            torch.cuda.empty_cache()

            if self.rank == 0:
                logging.info(f"[Dual-loop] Model state reset to train mode after old_log_probs computation (3x empty_cache)")

        # Total samples for correct gradient weighting
        ppo_total_samples = ppo_data.batch["input_ids"].size(0)
        sft_total_samples = sft_data.batch["input_ids"].size(0)

        if self.rank == 0:
            logging.info(f"Dual-loop samples: PPO={ppo_total_samples}, SFT={sft_total_samples}")

        # Single PPO epoch (dual-loop structure)
        for ppo_epoch_idx in range(self.config.ppo_epochs):
            # ======== Loop 1: PPO Updates ========
            # Use general PPO training logic
            # Note: Algorithm-specific metrics computed in trainer (advantages, etc.)
            ppo_epoch_metrics = self._ppo_train_one_epoch(
                data=ppo_data,
                temperature=temperature,
                call_optimizer_step=False,  # Defer optimizer step until after SFT loop
                loss_coef=ppo_loss_coef,    # Weight PPO loss for dual-loop
                progress_bar_desc="PPO Update (dual-loop)"
            )
            append_to_dict(metrics, ppo_epoch_metrics)

            # ======== Loop 2: SFT Updates ========
            # Use extracted SFT training logic
            sft_epoch_metrics, sft_accumulated_metrics = self._sft_train_one_epoch(
                sft_data=sft_data,
                temperature=temperature,
                sft_loss_coef=sft_loss_coef,
                total_samples=sft_total_samples,
                progress_bar_desc="SFT Update (dual-loop)"
            )
            append_to_dict(metrics, sft_epoch_metrics)

            # Log averaged SFT metrics (rank 0 only)
            if sft_accumulated_metrics:
                num_batches = len(sft_accumulated_metrics["sft_loss"])
                avg_sft_loss = sum(sft_accumulated_metrics["sft_loss"]) / num_batches
                avg_sft_ppl = sum(sft_accumulated_metrics["sft_perplexity"]) / num_batches
                total_tokens = sum(sft_accumulated_metrics["sft_num_valid_tokens"])
                print(f"\n[rank0] Dual-loop SFT averages across {num_batches} micro-batches:")
                print(f"  Avg SFT Loss: {avg_sft_loss:.6f}")
                print(f"  Avg SFT Perplexity: {avg_sft_ppl:.4f}")
                print(f"  Total Valid Tokens: {total_tokens}")

            # ======== Single Optimizer Step ========
            grad_norm, _ = self._optimizer_step(log_grad_stats=True, step_label="PPO+SFT")
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

            if self.rank == 0:
                self.update_step_count += 1

        # Add coefficient info to metrics
        coef_metrics = {
            "actor/sft_loss_coef": sft_loss_coef,
            "actor/ppo_loss_coef": ppo_loss_coef
        }
        append_to_dict(metrics, coef_metrics)

        # ======== BLOCK 4: Package old_log_probs and entropy for return to trainer ========
        # In worker reconstruction mode, trainer needs old_log_probs to compute metrics
        # and entropy for dynamic hashmap updates with "lowest_entropy" strategy
        if old_log_probs_for_return is not None:
            entropy_shape_info = f", entropy shape: {entropy_for_return.shape}" if entropy_for_return is not None else ""
            if self.rank == 0:
                logging.info(f"[Dual-loop] Packaging old_log_probs for return to trainer (shape: {old_log_probs_for_return.shape}{entropy_shape_info})")
            metrics["_old_log_probs_tensor"] = old_log_probs_for_return
            if entropy_for_return is not None:
                metrics["_entropy_tensor"] = entropy_for_return

        return metrics

    def update_policy_sft_only(self, sft_data: DataProto) -> Dict[str, Any]:
        """
        SFT-only update without PPO (for SFT-only training mode).

        This method performs supervised fine-tuning using expert trajectory data,
        bypassing all RL/PPO logic.

        Supports both direct pixel_values and obs_messages reconstruction modes.

        Args:
            sft_data: DataProto for SFT update (expert trajectories with labels)

        Returns:
            Metrics from SFT update
        """
        self.actor_module.train()

        temperature = sft_data.meta_info.get("temperature", 1.0)
        metrics = defaultdict(list)

        if self.rank == 0:
            logging.info(f"SFT-only update: processing {len(sft_data)} samples")

        # ======== BLOCK 1: Reconstruct multi_modal_inputs from obs_messages (if present) ========
        sft_data = self._reconstruct_data_if_needed(sft_data, data_name="SFT")

        # Move data to GPU after reconstruction (if any)
        sft_data = sft_data.to(torch.cuda.current_device())

        # Total samples for correct gradient weighting
        total_samples = sft_data.batch["input_ids"].size(0)

        # Iterate over ppo_epochs to train on same data multiple times (for convergence analysis)
        for ppo_epoch_idx in range(self.config.ppo_epochs):
            if self.rank == 0:
                logging.info(f"SFT-only epoch {ppo_epoch_idx + 1}/{self.config.ppo_epochs}")

            # Use extracted SFT training logic
            epoch_metrics, sft_accumulated_metrics = self._sft_train_one_epoch(
                sft_data=sft_data,
                temperature=temperature,
                sft_loss_coef=1.0,  # No coefficient weighting for SFT-only mode
                total_samples=total_samples,
                progress_bar_desc=f"SFT-only Update (epoch {ppo_epoch_idx + 1}/{self.config.ppo_epochs})"
            )
            append_to_dict(metrics, epoch_metrics)

            # Log averaged SFT metrics (rank 0 only)
            if sft_accumulated_metrics:
                num_batches = len(sft_accumulated_metrics["sft_loss"])
                avg_sft_loss = sum(sft_accumulated_metrics["sft_loss"]) / num_batches
                avg_sft_ppl = sum(sft_accumulated_metrics["sft_perplexity"]) / num_batches
                total_tokens = sum(sft_accumulated_metrics["sft_num_valid_tokens"])
                print(f"\n[rank0] SFT-only epoch {ppo_epoch_idx + 1} averages across {num_batches} micro-batches:")
                print(f"  Avg SFT Loss: {avg_sft_loss:.6f}")
                print(f"  Avg SFT Perplexity: {avg_sft_ppl:.4f}")
                print(f"  Total Valid Tokens: {total_tokens}")

            # Single optimizer step after all gradient accumulation
            grad_norm, _ = self._optimizer_step(log_grad_stats=True, step_label="SFT-only")
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

            if self.rank == 0:
                self.update_step_count += 1
                logging.info(f"SFT-only epoch {ppo_epoch_idx + 1}/{self.config.ppo_epochs} complete, step {self.update_step_count}, grad_norm={grad_norm.item():.6f}")

        return metrics

    def _compute_sft_loss(
        self,
        sft_inputs: Dict[str, torch.Tensor],
        temperature: float = 1.0
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute SFT loss using model's log_probs output (aligned with latest verl).

        This method now uses log_probs directly instead of manual logit computation,
        matching latest verl's losses.py:27-49 implementation for efficiency and simplicity.

        Args:
            sft_inputs: Dict containing input_ids, labels, loss_mask, attention_mask, position_ids, multi_modal_inputs
            temperature: Temperature for logits scaling (only used in standard mode)

        Returns:
            (sft_loss, metrics_dict)
        """
        input_ids = sft_inputs["input_ids"]
        attention_mask = sft_inputs["attention_mask"]
        position_ids = sft_inputs["position_ids"]
        labels = sft_inputs["labels"]
        loss_mask = sft_inputs["loss_mask"]  # Binary mask: 1=train, 0=ignore

        # Handle 3D position_ids for Qwen2-VL MRoPE
        if position_ids.dim() == 3:
            position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

        # Prepare multi-modal inputs
        multi_modal_inputs = {}
        if "multi_modal_inputs" in sft_inputs:
            for key in sft_inputs["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in sft_inputs["multi_modal_inputs"]], dim=0
                )

        batch_size, seq_len = input_ids.shape

        # Implement padding-free path (same as GRPO in _forward_micro_batch)
        if self.config.padding_free and self.use_fused_kernels:
            # Unpad input_ids BEFORE model forward (same as GRPO line 126-128)
            input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
            input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

            # Unpad position_ids to align rotary embeddings
            if position_ids.dim() == 3:
                position_ids_rmpad = (
                    index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                    .transpose(0, 1)
                    .unsqueeze(1)
                )
            else:
                position_ids_rmpad = index_first_axis(
                    rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                ).transpose(0, 1)

            # Model forward with UNPADDED inputs
            output = self.actor_module(
                input_ids=input_ids_rmpad,
                attention_mask=None,  # None for padding-free mode
                position_ids=position_ids_rmpad,
                **multi_modal_inputs,
                use_cache=False,
                temperature=temperature,
                return_dict=True,
            )

            # Model returns log_probs for non-padding tokens only
            if hasattr(output, 'log_probs') and output.log_probs is not None:
                log_probs = output.log_probs.squeeze(0)  # [total_nnz] non-padding only

                # Pad back to (bsz, seqlen) using indices
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seq_len
                )
                log_probs = full_log_probs.squeeze(-1)  # [batch, seq]
            else:
                # Fallback: compute from logits
                if hasattr(output, 'logits') and output.logits is not None:
                    logits = output.logits
                    if temperature != 1.0:
                        logits = logits / temperature
                    from verl.utils.torch_functional import logprobs_from_logits
                    labels_shifted = torch.roll(labels, shifts=-1, dims=1)
                    log_probs = logprobs_from_logits(logits, labels_shifted)
                else:
                    raise RuntimeError("Fused kernel mode enabled but model does not return log_probs or logits")
        else:
            # Standard mode: compute log_probs from logits
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **multi_modal_inputs,
                use_cache=False,
            )
            logits = output.logits

            # Apply temperature scaling
            if temperature != 1.0:
                logits = logits / temperature

            # Convert logits → log_probs using verl's optimized function
            from verl.utils.torch_functional import logprobs_from_logits

            # Shift labels for next-token prediction
            labels_shifted = torch.roll(labels, shifts=-1, dims=1)

            # Compute log_probs for target tokens
            log_probs = logprobs_from_logits(logits, labels_shifted)

        # CRITICAL: Left-shift loss_mask to align with log_probs
        # log_probs[i] corresponds to P(token[i+1] | token[:i+1])
        # So loss_mask needs to be shifted left by 1
        loss_mask_shifted = torch.roll(loss_mask, shifts=-1, dims=1)
        # Mask out the last position (no ground truth for next token after sequence end)
        loss_mask_shifted[:, -1] = 0

        # Compute SFT loss using new simplified function
        sft_loss, sft_metrics = core_algos.compute_sft_loss(
            log_probs=log_probs,
            loss_mask=loss_mask_shifted,
            reduction="mean"
        )

        return sft_loss, sft_metrics

    def _reconstruct_multi_modal_inputs_batch(
        self,
        obs_messages_batch: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Reconstruct multi_modal_inputs from obs_messages using processor.

        Wrapper around utility function for backward compatibility.
        """
        from verl.utils.reconstruction_utils import reconstruct_multi_modal_inputs_batch
        return reconstruct_multi_modal_inputs_batch(obs_messages_batch, self.processor)

    def _reconstruct_data_if_needed(self, data: DataProto, data_name: str = "data") -> DataProto:
        """
        Reconstruct multi_modal_inputs from obs_messages if present.

        Shared logic extracted from update_policy_sft_only, update_policy_with_sft,
        and update_policy_with_obs_messages.

        Args:
            data: DataProto that may contain obs_messages
            data_name: Name for logging (e.g., "PPO", "SFT")

        Returns:
            DataProto with obs_messages replaced by multi_modal_inputs (if reconstruction occurred)
        """
        if "obs_messages" in data.non_tensor_batch:
            if self.rank == 0:
                logging.info(f"[{data_name} Worker Reconstruction] Reconstructing multi_modal_inputs from obs_messages")

            # Reconstruct multi_modal_inputs (obs_messages → pixel_values)
            obs_messages_batch = data.non_tensor_batch["obs_messages"]
            multi_modal_inputs_reconstructed = self._reconstruct_multi_modal_inputs_batch(obs_messages_batch)

            # Replace obs_messages with reconstructed pixel_values
            data.non_tensor_batch["multi_modal_inputs"] = np.array(multi_modal_inputs_reconstructed, dtype=object)

            if self.rank == 0:
                logging.info(f"[{data_name} Worker Reconstruction] Reconstructed {len(multi_modal_inputs_reconstructed)} samples (on CPU)")

            # CRITICAL MEMORY CLEANUP
            del data.non_tensor_batch["obs_messages"]
            import gc
            gc.collect()

            if self.rank == 0:
                logging.info(f"[{data_name} Worker Reconstruction] Cleaned up reconstruction memory")

        return data

    def _compute_success_trace_stats(
        self,
        log_probs: torch.Tensor,
        entropy: torch.Tensor,
        response_mask: torch.Tensor,
        rewards: torch.Tensor,
        uid: np.ndarray,
        success_threshold: float = 0.0
    ) -> Dict[str, Any]:
        """
        Compute per-group statistics for success traces.

        For each group (identified by uid), computes avg/min/max/std of log_probs and entropy
        for all valid tokens in successful traces (reward > success_threshold).

        Also computes aggregate statistics across ALL groups.

        Args:
            log_probs: [batch, seq_len] - per-token log probabilities
            entropy: [batch, seq_len] - per-token entropy
            response_mask: [batch, seq_len] - 1 for valid tokens, 0 for padding
            rewards: [batch] - trace-level rewards
            uid: [batch] - group identifier for each trace
            success_threshold: threshold above which a trace is considered success

        Returns:
            Dict with per-group and aggregate statistics
        """
        # Identify success traces: reward > threshold
        is_success = rewards > success_threshold

        if not is_success.any():
            return {}  # No success traces in batch

        # Group by uid
        unique_uids = np.unique(uid)
        stats = {}

        # For aggregate stats
        all_lp_global = []
        all_ent_global = []
        total_success_traces = 0

        for gid in unique_uids:
            group_mask = (uid == gid)
            success_in_group = is_success[torch.from_numpy(group_mask).to(is_success.device)]

            if not success_in_group.any():
                continue  # Skip groups with no success

            # Get indices of success traces in this group
            group_indices = np.where(group_mask)[0]
            success_indices = group_indices[success_in_group.cpu().numpy()]
            total_success_traces += len(success_indices)

            # Collect all valid tokens from success traces
            all_log_probs = []
            all_entropy = []

            for idx in success_indices:
                mask = response_mask[idx] > 0
                if mask.any():
                    all_log_probs.append(log_probs[idx][mask])
                    all_entropy.append(entropy[idx][mask])
                    # Also collect for global stats
                    all_lp_global.append(log_probs[idx][mask])
                    all_ent_global.append(entropy[idx][mask])

            if not all_log_probs:
                continue

            # Concatenate and compute per-group stats
            lp = torch.cat(all_log_probs)
            ent = torch.cat(all_entropy)

            stats[f"success_trace/{gid}/log_prob_avg"] = lp.mean().item()
            stats[f"success_trace/{gid}/log_prob_min"] = lp.min().item()
            stats[f"success_trace/{gid}/log_prob_max"] = lp.max().item()
            stats[f"success_trace/{gid}/log_prob_std"] = lp.std().item() if lp.numel() > 1 else 0.0

            stats[f"success_trace/{gid}/entropy_avg"] = ent.mean().item()
            stats[f"success_trace/{gid}/entropy_min"] = ent.min().item()
            stats[f"success_trace/{gid}/entropy_max"] = ent.max().item()
            stats[f"success_trace/{gid}/entropy_std"] = ent.std().item() if ent.numel() > 1 else 0.0

            stats[f"success_trace/{gid}/num_traces"] = len(success_indices)
            stats[f"success_trace/{gid}/num_tokens"] = lp.numel()

        # Aggregate stats across ALL groups
        if all_lp_global:
            lp_all = torch.cat(all_lp_global)
            ent_all = torch.cat(all_ent_global)

            stats["success_trace/all/log_prob_avg"] = lp_all.mean().item()
            stats["success_trace/all/log_prob_min"] = lp_all.min().item()
            stats["success_trace/all/log_prob_max"] = lp_all.max().item()
            stats["success_trace/all/log_prob_std"] = lp_all.std().item() if lp_all.numel() > 1 else 0.0

            stats["success_trace/all/entropy_avg"] = ent_all.mean().item()
            stats["success_trace/all/entropy_min"] = ent_all.min().item()
            stats["success_trace/all/entropy_max"] = ent_all.max().item()
            stats["success_trace/all/entropy_std"] = ent_all.std().item() if ent_all.numel() > 1 else 0.0

            stats["success_trace/all/num_traces"] = total_success_traces
            stats["success_trace/all/num_tokens"] = lp_all.numel()
            stats["success_trace/all/num_groups"] = len([g for g in unique_uids if (uid == g).any() and is_success[torch.from_numpy(uid == g).to(is_success.device)].any()])

        return stats

    def _compute_old_log_probs_for_data(self, data: DataProto, data_name: str = "data") -> DataProto:
        """
        Compute old_log_probs and entropy for data and add to DataProto.

        This is needed in worker reconstruction mode because old_log_probs are not
        computed centrally. Shared logic extracted from update_policy_with_obs_messages.

        Also computes success trace statistics (log_prob and entropy) for each group
        and stores them in self._last_success_stats for later retrieval.

        Note: Entropy is always computed (no extra overhead since _forward_micro_batch
        already computes it). The trainer can use entropy for dynamic hashmap updates
        with the "lowest_entropy" strategy.

        Args:
            data: DataProto with multi_modal_inputs (after reconstruction)
            data_name: Name for logging (e.g., "PPO", "SFT")

        Returns:
            DataProto with old_log_probs and entropy added
        """
        if self.rank == 0:
            logging.info(f"[{data_name}] Computing old_log_probs + entropy with reconstructed multi_modal_inputs")

        # Compute old_log_probs and entropy using reconstructed multi_modal_inputs
        # Note: entropy is always computed since _forward_micro_batch already computes it
        with torch.no_grad():
            old_log_probs, entropy = self.compute_log_prob(data)  # Returns GPU tensors

            # Compute success trace stats (reconstruction mode only)
            self._last_success_stats = {}
            if ("uid" in data.non_tensor_batch and
                "rewards" in data.batch and
                "response_mask" in data.batch):
                self._last_success_stats = self._compute_success_trace_stats(
                    log_probs=old_log_probs,
                    entropy=entropy,
                    response_mask=data.batch["response_mask"],
                    rewards=data.batch["rewards"],
                    uid=data.non_tensor_batch["uid"],
                    success_threshold=getattr(self.config, 'success_threshold', 0.0)
                )
                if self.rank == 0 and self._last_success_stats:
                    logging.info(f"[{data_name}] Success trace stats computed:")
                    # Log aggregate stats first
                    for key in sorted(self._last_success_stats.keys()):
                        if key.startswith("success_trace/all/"):
                            value = self._last_success_stats[key]
                            if isinstance(value, float):
                                logging.info(f"  {key}: {value:.4f}")
                            else:
                                logging.info(f"  {key}: {value}")

            # CRITICAL: Move tensors to CPU
            # Reason: When data.split() is called in training loop, it creates VIEWS of tensors
            # If tensors stay on GPU, all views reference the full GPU tensor (wastes memory)
            # By moving to CPU, views reference CPU memory, then each micro_batch moves its slice to GPU
            old_log_probs = old_log_probs.cpu()
            entropy = entropy.cpu()

            # Create a DataProto with old_log_probs and entropy
            old_lp_proto = DataProto.from_dict(
                tensors={"old_log_probs": old_log_probs, "entropy": entropy},
                meta_info={}
            )

            # TensorDict may be locked after preprocess_data
            was_locked = data.batch.is_locked
            if was_locked:
                data.batch.unlock_()

            data = data.union(old_lp_proto)

            if was_locked:
                data.batch.lock_()

        # CRITICAL: Free activation memory from old_log_probs computation
        # Triple empty_cache() for aggressive cleanup before training loop
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()

        if self.rank == 0:
            logging.info(f"[{data_name}] Computed old_log_probs shape {old_log_probs.shape}, entropy shape {entropy.shape} (moved to CPU), cleared activation memory (3x empty_cache)")

        return data

    def update_policy_with_obs_messages(self, data: DataProto) -> Dict[str, Any]:
        """
        Update policy with obs_messages reconstruction (worker reconstruction path).

        This method handles step-GRPO training when using worker-side reconstruction:
        1. BLOCK 1: Reconstructs multi_modal_inputs from obs_messages using processor
        2. BLOCK 2: Computes old_log_probs with reconstructed inputs
        3. BLOCK 3: Runs training loop

        Args:
            data: DataProto with obs_messages in non_tensor_batch

        Returns:
            Training metrics dict with old_log_probs tensor included
        """
        self.actor_module.train()

        # Validate obs_messages exists
        if "obs_messages" not in data.non_tensor_batch:
            raise ValueError(
                "obs_messages not found in non_tensor_batch. "
                "Expected for reconstruction mode."
            )

        if self.rank == 0:
            logging.info(f"update_policy_with_obs_messages: Starting with obs_messages reconstruction")

        temperature = data.meta_info["temperature"]
        adv_estimator = data.meta_info.get("adv_estimator", "gae")

        metrics = defaultdict(list)

        # ======== BLOCK 1: Reconstruct multi_modal_inputs from obs_messages ========
        data = self._reconstruct_data_if_needed(data, data_name="Step-GRPO Worker Reconstruction")

        # Move data to GPU after reconstruction
        data = data.to(torch.cuda.current_device())

        # ======== BLOCK 2: Compute old_log_probs and entropy with reconstructed inputs ========
        # Save old_log_probs and entropy for returning to trainer (worker reconstruction path)
        old_log_probs_for_return = None
        entropy_for_return = None

        if "old_log_probs" not in data.batch:
            data = self._compute_old_log_probs_for_data(data, data_name="Step-GRPO")

            # Debug: log keys in data.batch after _compute_old_log_probs_for_data
            if self.rank == 0:
                batch_keys = list(data.batch.keys()) if data.batch is not None else []
                logging.info(f"[DEBUG] data.batch keys after _compute_old_log_probs_for_data: {batch_keys}")
                logging.info(f"[DEBUG] 'entropy' in data.batch: {'entropy' in data.batch}")

            # Save old_log_probs and entropy for return
            old_log_probs_for_return = data.batch["old_log_probs"].clone()
            if "entropy" in data.batch:
                entropy_for_return = data.batch["entropy"].clone()
            else:
                if self.rank == 0:
                    logging.warning(f"[DEBUG] entropy NOT in data.batch! This should not happen.")

        # ======== CRITICAL: Reset model state to match centralized flow ========
        # After compute_log_prob, model is in eval mode with potential buffer pollution
        # Must reset to clean train state before training loop

        # 1. Set model back to train mode (compute_log_prob set it to eval)
        self.actor_module.train()

        # 2. Triple CUDA cache clear for aggressive cleanup (already done in helper, but repeat for safety)
        # This is critical to free all activation memory before training loop
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.empty_cache()

        if self.rank == 0:
            logging.info(f"[Model State Reset] Model set to train mode, CUDA cache cleared (3x empty_cache)")

        # ======== BLOCK 3: Training loop (step-GRPO only) ========
        if self.rank == 0:
            logging.info(f"BLOCK 3: Running training loop (adv_estimator={adv_estimator})")

        # Use general PPO training logic (works for all advantage estimators)
        total_samples = data.batch["input_ids"].size(0)

        if self.rank == 0:
            print(f"update_policy_with_obs_messages: processing {total_samples} samples ({adv_estimator})")

        for _ in range(self.config.ppo_epochs):
            epoch_metrics = self._ppo_train_one_epoch(
                data=data,
                temperature=temperature,
                call_optimizer_step=True,
                loss_coef=1.0,
                progress_bar_desc=f"Update policy ({adv_estimator})"
            )
            append_to_dict(metrics, epoch_metrics)
            self.update_step_count += 1

        if self.rank == 0:
            logging.info(f"BLOCK 3 Complete: Training finished (step-GRPO)")

        # ======== BLOCK 4: Package old_log_probs and entropy for return to trainer ========
        # In worker reconstruction mode, trainer needs old_log_probs to compute metrics
        # and entropy for dynamic hashmap updates with "lowest_entropy" strategy
        # Store in special keys that will be extracted by wrapper
        if self.rank == 0:
            entropy_shape_info = f", entropy shape: {entropy_for_return.shape}" if entropy_for_return is not None else ""
            logging.info(f"BLOCK 4: Packaging old_log_probs for return to trainer (shape: {old_log_probs_for_return.shape}{entropy_shape_info})")

        metrics["_old_log_probs_tensor"] = old_log_probs_for_return
        if entropy_for_return is not None:
            metrics["_entropy_tensor"] = entropy_for_return

        # ======== BLOCK 5: Add success trace stats to metrics ========
        if hasattr(self, '_last_success_stats') and self._last_success_stats:
            for key, value in self._last_success_stats.items():
                metrics[key] = value
            if self.rank == 0:
                logging.info(f"BLOCK 5: Added {len(self._last_success_stats)} success trace stats to metrics")

        return metrics
