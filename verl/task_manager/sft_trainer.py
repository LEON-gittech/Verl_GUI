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

import logging
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.data

from verl.protocol import DataProto, pad_dataproto_to_divisor
from verl.trainer.config import PPOConfig
from verl.utils.sft_dataset import (
    SFTTraceDataset,
    collate_sft_traces_parallel,
    SFTLatexOCRDataset,
    collate_latex_ocr_samples
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - SFTTrainer - %(message)s")


class SFTTrainer:
    """
    Handles SFT-only training mode operations, including dataloader creation,
    data preprocessing, and checkpoint saving.
    """

    def __init__(self, config: PPOConfig, trainer_actor):
        """
        Initialize the SFT trainer.

        Args:
            config: Training configuration
            trainer_actor: The trainer actor/worker group for model training
        """
        self.config = config
        self.trainer_actor = trainer_actor

        # Detect dataset type
        self.dataset_type = self._detect_dataset_type()
        logging.info(f"Detected dataset type: {self.dataset_type}")

        # Create SFT dataloader
        logging.info("SFT-only mode enabled, creating SFT dataloader")
        self._create_sft_dataloader()
        logging.info("SFT dataloader initialized successfully.")

    def _detect_dataset_type(self) -> str:
        """
        Detect dataset type based on directory structure.

        Returns:
            "traces" or "latex_ocr"
        """
        dataset_path = Path(self.config.data.expert_dataset_path)

        # Check for sample_*.pt files (LaTeX OCR pattern)
        sample_files = list(dataset_path.glob("sample_*.pt"))
        if sample_files:
            return "latex_ocr"

        # Check for domain subdirectories (trace pattern)
        domain_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
        if domain_dirs:
            return "traces"

        # Default to traces
        logging.warning(f"Could not detect dataset type from {dataset_path}, defaulting to 'traces'")
        return "traces"

    def _create_sft_dataloader(self) -> None:
        """
        Create dataloader for SFT-only mode.
        Supports both trace-based and LaTeX OCR datasets.
        """
        if not self.config.data.expert_dataset_path:
            raise ValueError("SFT-only mode requires data.expert_dataset_path to be configured")

        if self.dataset_type == "latex_ocr":
            # Create LaTeX OCR dataset
            sft_dataset = SFTLatexOCRDataset(self.config.data.expert_dataset_path)
            collate_fn = collate_latex_ocr_samples

            self.sft_dataloader = torch.utils.data.DataLoader(
                dataset=sft_dataset,
                batch_size=self.config.data.expert_batch_size,
                shuffle=self.config.data.shuffle_expert,
                collate_fn=collate_fn,
                num_workers=0,
                pin_memory=False,
                drop_last=False
            )

            logging.info(f"LaTeX OCR dataloader created: {len(sft_dataset)} samples, "
                        f"batch_size={self.config.data.expert_batch_size}, "
                        f"{len(self.sft_dataloader)} batches per epoch")

        else:
            # Create trace-level dataset
            sft_dataset = SFTTraceDataset(self.config.data.expert_dataset_path)

            # Get parallel workers config (default to 8 if not specified)
            parallel_workers = getattr(self.config.data, 'expert_parallel_workers', 8)

            # Partial function to bind expert_dataset_path and max_workers for collate
            collate_fn = partial(collate_sft_traces_parallel,
                                expert_dataset_path=self.config.data.expert_dataset_path,
                                max_workers=parallel_workers)

            # Create dataloader with trace-level batching
            # CRITICAL: num_workers=0 to avoid multiprocessing hangs between epochs
            # With num_workers>0, worker cleanup can deadlock at epoch boundaries
            # Note: Parallelism is handled inside collate_fn via ThreadPoolExecutor
            self.sft_dataloader = torch.utils.data.DataLoader(
                dataset=sft_dataset,
                batch_size=self.config.data.expert_batch_size,  # Number of traces
                shuffle=self.config.data.shuffle_expert,
                collate_fn=collate_fn,  # Returns flattened list of steps (parallel loading)
                num_workers=0,  # Single-process to avoid epoch boundary hangs
                pin_memory=False,
                drop_last=False
            )

            logging.info(f"Trace dataloader created: {len(sft_dataset)} traces, "
                        f"batch_size={self.config.data.expert_batch_size} traces per batch, "
                        f"{len(self.sft_dataloader)} batches per epoch, "
                        f"parallel_workers={parallel_workers}")

    def _construct_sft_dataproto_from_steps(self, sft_steps: List[Dict]):
        """
        Convert list of step dictionaries into padded DataProto.
        Reuses the exact padding logic from AsyncRayPPOTrainer._construct_sft_dataproto.

        Supports both direct pixel_values and obs_messages reconstruction modes.

        Args:
            sft_steps: List of step dicts from multiple traces

        Returns:
            Padded DataProto ready for training (BEFORE world_size padding)
        """
        if not sft_steps:
            return None

        # Determine max length
        max_len = max(step["input_ids"].size(-1) for step in sft_steps)
        pad_token_id = self.config.data.pad_token_id
        # Keep data on CPU - align with RL logic where TaskManager keeps data on CPU
        # and only trainer workers move data to GPU when needed
        device = torch.device("cpu")

        # Left-pad all steps to max_len
        padded_input_ids = []
        padded_attention_mask = []
        padded_position_ids = []
        padded_labels = []
        padded_loss_mask = []
        multi_modal_list = []
        obs_messages_list = []  # For reconstruction mode

        for step in sft_steps:
            step_len = step["input_ids"].size(-1)
            pad_len = max_len - step_len

            if pad_len > 0:
                # Left-pad input_ids
                input_ids = torch.cat([
                    torch.full((pad_len,), pad_token_id, dtype=step["input_ids"].dtype, device=device),
                    step["input_ids"].to(device)
                ])
                # Left-pad attention_mask
                attention_mask = torch.cat([
                    torch.zeros(pad_len, dtype=step["attention_mask"].dtype, device=device),
                    step["attention_mask"].to(device)
                ])
                # Left-pad position_ids (3D: [3, seq_len])
                position_ids = torch.cat([
                    torch.ones((3, pad_len), dtype=step["position_ids"].dtype, device=device),
                    step["position_ids"].to(device)
                ], dim=1)
                # Left-pad labels with -100
                labels = torch.cat([
                    torch.full((pad_len,), -100, dtype=step["labels"].dtype, device=device),
                    step["labels"].to(device)
                ])
                # Left-pad loss_mask with 0
                loss_mask = torch.cat([
                    torch.zeros(pad_len, dtype=torch.float32, device=device),
                    step["loss_mask"].to(device)
                ])
            else:
                input_ids = step["input_ids"].to(device)
                attention_mask = step["attention_mask"].to(device)
                position_ids = step["position_ids"].to(device)
                labels = step["labels"].to(device)
                loss_mask = step["loss_mask"].to(device)

            padded_input_ids.append(input_ids)
            padded_attention_mask.append(attention_mask)
            padded_position_ids.append(position_ids)
            padded_labels.append(labels)
            padded_loss_mask.append(loss_mask)

            # Collect multi-modal inputs based on available data
            if "obs_messages" in step:
                # Reconstruction mode: store obs_messages for later reconstruction
                obs_messages_list.append(step["obs_messages"])
                # Placeholder for multi_modal_inputs (will be reconstructed later)
                multi_modal_list.append({})
            else:
                # Direct mode: store pixel_values directly
                mm_dict = {}
                if step.get("pixel_values") is not None:
                    mm_dict["pixel_values"] = step["pixel_values"].to(device)
                if step.get("image_grid_thw") is not None:
                    mm_dict["image_grid_thw"] = step["image_grid_thw"].to(device)
                multi_modal_list.append(mm_dict)

        # Stack into batched tensors
        batch_dict = {
            "input_ids": torch.stack(padded_input_ids),
            "attention_mask": torch.stack(padded_attention_mask),
            "position_ids": torch.stack(padded_position_ids),
            "labels": torch.stack(padded_labels),
            "loss_mask": torch.stack(padded_loss_mask),
        }

        # Build non-tensor dict based on data mode
        non_tensor_dict = {}

        if obs_messages_list:
            # Reconstruction mode: include obs_messages for centralized reconstruction
            non_tensor_dict["obs_messages"] = np.array(obs_messages_list, dtype=object)
            # Empty multi_modal_inputs as placeholder (will be filled by reconstruction)
            non_tensor_dict["multi_modal_inputs"] = np.array(multi_modal_list, dtype=object)
            logging.info(f"SFT DataProto in reconstruction mode ({len(obs_messages_list)} obs_messages)")
        else:
            # Direct mode: include pixel_values directly
            non_tensor_dict["multi_modal_inputs"] = np.array(multi_modal_list, dtype=object)
            logging.info(f"SFT DataProto in direct mode (pixel_values included)")

        sft_proto = DataProto.from_dict(tensors=batch_dict, non_tensors=non_tensor_dict)
        sft_proto.meta_info["is_sft"] = True
        sft_proto.meta_info["pad_token_id"] = pad_token_id

        logging.info(f"Constructed SFT DataProto with {len(sft_steps)} expert steps")
        return sft_proto

    def run_sft_only(self):
        """
        SFT-only training loop with trace-level batching.
        Matches the exact workflow from dual-loop SFT training.
        Bypasses all rollout interaction.
        """
        logging.info(f"=== Starting SFT-only mode ===")
        logging.info(f"Dataset type: {self.dataset_type}")
        logging.info(f"Dataset: {self.config.data.expert_dataset_path}")
        logging.info(f"Batches per epoch: {len(self.sft_dataloader)}")
        logging.info(f"Total epochs: {self.config.data.expert_epochs}")

        # Get world_size, micro_batch_size, and padding strategy
        world_size = self.trainer_actor.actor_rollout_wg.world_size
        micro_batch_size = self.config.worker.actor.micro_batch_size_per_device_for_update
        padding_strategy = getattr(self.config.algorithm, "padding_strategy", "repeat")

        # Pad to world_size only (aligned with step-GRPO logic)
        # The last micro-batch on each rank can contain fewer samples than micro_batch_size
        # This reduces padding overhead and matches step-GRPO's proven approach
        pad_divisor = world_size

        logging.info(f"World size: {world_size}, Micro batch size: {micro_batch_size}, "
                    f"Pad divisor: {pad_divisor} (only world_size, last micro-batch can be smaller), "
                    f"Padding strategy: {padding_strategy}")

        # Determine checkpoint save frequency based on dataset type
        checkpoint_save_freq = 4 if self.dataset_type == "latex_ocr" else 1
        logging.info(f"Checkpoint save frequency: every {checkpoint_save_freq} epoch(s) for {self.dataset_type} dataset")

        # Note: Visual encoder freezing is configured via actor.freeze_vision_tower in worker config
        # and applied automatically during FSDP worker initialization in fsdp_workers.py

        for epoch in range(self.config.data.expert_epochs):
            logging.info(f"\n=== Starting SFT epoch {epoch + 1}/{self.config.data.expert_epochs} ===")

            for batch_idx, sft_steps in enumerate(self.sft_dataloader):
                num_traces = self.config.data.expert_batch_size if self.dataset_type == "traces" else None
                num_steps = len(sft_steps)

                if self.dataset_type == "traces":
                    logging.info(f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(self.sft_dataloader)}: "
                               f"{num_steps} steps from {num_traces} traces")
                else:
                    logging.info(f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(self.sft_dataloader)}: "
                               f"{num_steps} samples")

                # Step 1: Convert to DataProto (left-padded to max_len)
                sft_proto = self._construct_sft_dataproto_from_steps(sft_steps)

                if sft_proto is None:
                    logging.warning("Empty SFT batch, skipping")
                    continue

                # Step 2: Pad to pad_divisor for uniform distribution across ranks
                try:
                    sft_batch_padded, sft_pad_size = pad_dataproto_to_divisor(
                        sft_proto,
                        pad_divisor,  # world_size only
                        padding_strategy=padding_strategy
                    )
                    logging.info(
                        f"SFT batch padded to {len(sft_batch_padded)} samples "
                        f"(added {sft_pad_size} padding samples) for uniform distribution: "
                        f"{len(sft_batch_padded)}/{world_size}={len(sft_batch_padded)//world_size} per rank "
                        f"(last micro-batch may be smaller than {micro_batch_size})"
                    )
                except Exception as e:
                    logging.warning(f"Failed to pad SFT batch to divisor, proceeding without padding: {e}")
                    sft_batch_padded = sft_proto

                # Step 3: Train (call trainer's SFT-only method)
                self.trainer_actor.train_sft_only(sft_batch_padded)

            logging.info(f"=== Completed SFT epoch {epoch + 1}/{self.config.data.expert_epochs} ===")

            # Save checkpoint based on frequency
            # For traces: save every epoch
            # For latex_ocr: save every 4 epochs
            should_save = ((epoch + 1) % checkpoint_save_freq == 0) or (epoch + 1 == self.config.data.expert_epochs)
            if should_save:
                logging.info(f"Saving checkpoint for epoch {epoch + 1}...")
                checkpoint_path = self._save_sft_checkpoint(epoch + 1)
                logging.info(f"Checkpoint saved to: {checkpoint_path}")
            else:
                logging.info(f"Skipping checkpoint for epoch {epoch + 1} (save frequency: every {checkpoint_save_freq} epoch(s))")

        logging.info(f"\n=== SFT-only training complete! ===")
        logging.info(f"Total steps: {self.trainer_actor.global_step}")
        if checkpoint_save_freq == 1:
            logging.info(f"Total epochs: {self.config.data.expert_epochs}, checkpoints saved for each epoch")
        else:
            logging.info(f"Total epochs: {self.config.data.expert_epochs}, checkpoints saved every {checkpoint_save_freq} epoch(s)")

    def _save_sft_checkpoint(self, epoch: int) -> str:
        """
        Save merged checkpoint for SFT-only mode using FSDP checkpoint manager.
        Saves only merged checkpoint locally (no FSDP shards, no optimizer, no Azure upload).

        Args:
            epoch: Current SFT epoch number

        Returns:
            Local path where merged checkpoint was saved
        """
        # Use /mnt/azure_checkpoints as base directory (matches storage config)
        base_dir = getattr(self.config.storage.azure, 'temp_dir', '/mnt/azure_checkpoints') if hasattr(self.config.storage, 'azure') else '/mnt/azure_checkpoints'

        # Create subdirectory using experiment_prefix
        experiment_prefix = getattr(self.config.storage, 'experiment_prefix', 'sft_experiment')

        # CRITICAL: Use global_step format instead of sft_epoch to match checkpoint manager's regex pattern
        # The checkpoint manager expects paths like "global_step_N" to extract step number
        # Map epoch to a step number for compatibility (epoch 1 -> step 1000, epoch 2 -> step 2000, etc.)
        step_for_epoch = epoch * 1000
        checkpoint_path = f"{base_dir}/{experiment_prefix}/global_step_{step_for_epoch}"

        logging.info(f"Saving SFT merged checkpoint for epoch {epoch} (as step {step_for_epoch}) to: {checkpoint_path}")

        # Use the actor_rollout_wg's checkpoint manager to save merged checkpoint
        # This handles all FSDP state gathering and merging correctly
        merged_local_path = self.trainer_actor.actor_rollout_wg.save_merged_checkpoint(
            checkpoint_path,
            save_optimizer=False  # No optimizer for SFT-only mode (smaller checkpoint)
        )

        # Handle case where save_merged_checkpoint returns a list (multi-rank)
        if isinstance(merged_local_path, list):
            merged_local_path = merged_local_path[0]

        logging.info(f"Merged checkpoint saved at: {merged_local_path}")

        # Synchronize all ranks after checkpoint save
        if dist.is_initialized():
            dist.barrier()
            logging.info("Synchronized all ranks after SFT checkpoint save")

        # Create SUCCESS marker for atomicity (only on rank 0)
        if not dist.is_initialized() or dist.get_rank() == 0:
            success_marker = Path(merged_local_path) / "SUCCESS"
            success_marker.touch()
            logging.info(f"Created SUCCESS marker: {success_marker}")

        logging.info(f"SFT checkpoint for epoch {epoch} saved successfully")
        return str(merged_local_path)
