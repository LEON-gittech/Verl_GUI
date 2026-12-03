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
Async step record processor for step-GRPO dual-pipeline architecture.

This module implements background processing for full tokenization and step record caching,
allowing the main rollout thread to continue with lightweight tokenization and vLLM inference.
"""

import copy
import logging
import time
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tensordict import TensorDict

from verl.protocol import DataProto
from verl.utils.osworld import OSWorldDataset, collate_fn_dataproto

logger = logging.getLogger(__name__)


def shallow_copy_message(msg: Dict) -> Dict:
    """
    Shallow copy a single message dict.

    For obs_messages, the structure is typically:
    {"role": "user", "content": [{"type": "image", "image": PIL.Image}, {"type": "text", "text": "..."}]}

    We avoid deepcopy of PIL images (which is very expensive ~6MB/image) by:
    - Creating new dicts for the outer message
    - Shallow copying content items (images are referenced, not copied)
    - The caller must ensure the original images are not mutated

    This is safe because:
    1. PIL images are not mutated during processing
    2. The tensor conversion creates new memory anyway
    """
    if msg is None:
        return None

    new_msg = {"role": msg.get("role", "")}

    content = msg.get("content")
    if content is None:
        return new_msg

    if isinstance(content, list):
        # Content is a list of items (text, image, etc.)
        new_content = []
        for item in content:
            if isinstance(item, dict):
                # Shallow copy the item dict - PIL images are referenced, not copied
                new_content.append(item.copy())
            else:
                # String or other primitive, just reference
                new_content.append(item)
        new_msg["content"] = new_content
    elif isinstance(content, str):
        # Simple string content
        new_msg["content"] = content
    else:
        # Unknown format, fall back to reference
        new_msg["content"] = content

    return new_msg


def shallow_copy_messages_list(msgs: List[Dict]) -> List[Dict]:
    """
    Shallow copy a list of messages.

    This avoids the expensive deepcopy of PIL images while still
    creating new dict objects to prevent mutation issues.
    """
    if msgs is None:
        return None
    return [shallow_copy_message(m) for m in msgs]


class AsyncStepRecordProcessor:
    """
    Background processor for step-GRPO step record caching.

    Architecture:
    - Main thread: Light tokenization → vLLM → Env execution
    - Background thread: Full tokenization → Cache step records

    Key Features:
    - Non-blocking submission of step processing tasks
    - Deep copy of action_batch to avoid race conditions
    - Synchronization point at end of rollout loop
    - Polling for completed records
    """

    def __init__(
        self,
        tokenizer,
        processor,
        config,
        step_records_map: List[List[Dict[str, Any]]],
    ):
        """
        Initialize async step record processor.

        Args:
            tokenizer: Tokenizer for text processing
            processor: Processor for image + text
            config: PPO configuration
            step_records_map: Shared container for storing step records
        """
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.step_records_map = step_records_map

        # Single-threaded executor (CPU-bound tokenization, not I/O-bound)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="step_record_processor")

        # Track submitted futures: {step_idx: Future}
        self.pending_futures: Dict[int, Any] = {}

        logger.info("AsyncStepRecordProcessor initialized")

    def submit_step_for_processing(
        self,
        step_idx: int,
        obs_messages_list: List[List[Dict]],
        valid_env_idx: List[int],
        response_ids: torch.Tensor,
        meta_info: Dict[str, Any],
    ):
        """
        Submit a step for background processing (non-blocking).

        Args:
            step_idx: Step index for tracking
            obs_messages_list: List of obs_messages (already truncated in main thread)
            valid_env_idx: Valid environment indices
            response_ids: Response token IDs from vLLM (minimal mode output)
            meta_info: Metadata including eos_token_id, etc.
        """
        submit_start = time.perf_counter()

        # Clone response_ids to avoid race conditions (main thread may modify)
        response_ids_copy = response_ids.clone().detach().cpu()

        # OPTIMIZATION: Use shallow copy for obs_messages instead of deep copy
        # Deep copy of 384 samples with PIL images (~4.6GB) took 10-20s
        # Shallow copy references images (safe because they're not mutated) and takes <100ms
        shallow_copy_start = time.perf_counter()
        obs_messages_copy = [shallow_copy_messages_list(msgs) for msgs in obs_messages_list]
        shallow_copy_time = (time.perf_counter() - shallow_copy_start) * 1000

        # valid_env_idx is a list of ints - shallow copy is sufficient
        valid_env_idx_copy = list(valid_env_idx)

        # meta_info typically contains small primitives, deep copy is fine and fast
        meta_info_copy = copy.deepcopy(meta_info)

        submit_time = (time.perf_counter() - submit_start) * 1000

        # Submit to background thread
        future = self.executor.submit(
            self._process_step_background,
            step_idx,
            obs_messages_copy,
            valid_env_idx_copy,
            response_ids_copy,
            meta_info_copy,
        )
        self.pending_futures[step_idx] = future

        logger.info(
            f"Step {step_idx}: Submitted for background processing "
            f"(shallow_copy={shallow_copy_time:.1f}ms, total_submit={submit_time:.1f}ms)"
        )

    def _process_step_background(
        self,
        step_idx: int,
        obs_messages_list: List[List[Dict]],
        valid_env_idx: List[int],
        response_ids: torch.Tensor,
        meta_info: Dict[str, Any],
    ):
        """
        Background thread: Full tokenization + stitching + create step records.

        This method runs in a separate thread and performs the heavy operations
        that were blocking the main rollout loop.

        Args:
            step_idx: Step index
            obs_messages_list: List of obs_messages snapshots (already truncated)
            valid_env_idx: Valid environment indices
            response_ids: Response token IDs from vLLM minimal mode
            meta_info: Metadata (eos_token_id, etc.)
        """
        process_start = time.perf_counter()
        timings = {}

        try:
            # HEAVY OPERATION 1: Full tokenization with processor()
            # obs_messages_list is already truncated in main thread, no need to re-truncate
            full_tok_start = time.perf_counter()
            vllm_batch_full = self._full_tokenization(obs_messages_list)
            timings["full_tokenization"] = (time.perf_counter() - full_tok_start) * 1000

            # HEAVY OPERATION 2: Stitch prompt + response tensors
            # Mirrors vllm_rollout_spmd.py stitching logic
            # Note: stitched_batch already contains vllm_batch_full.non_tensor_batch (multimodal inputs)
            stitch_start = time.perf_counter()
            stitched_batch = self._stitch_prompt_response(
                vllm_batch_full,
                response_ids,
                meta_info
            )
            timings["stitch_tensors"] = (time.perf_counter() - stitch_start) * 1000

            # Cache step records using stitched data
            cache_start = time.perf_counter()
            self._cache_step_records(
                step_idx,
                valid_env_idx,
                stitched_batch,
                obs_messages_list=obs_messages_list,  # Pass for obs_messages storage
            )
            timings["cache_records"] = (time.perf_counter() - cache_start) * 1000

            total_time = (time.perf_counter() - process_start) * 1000
            logger.info(
                f"Step {step_idx}: Background processing completed in {total_time:.1f}ms "
                f"(full_tok={timings['full_tokenization']:.1f}ms, "
                f"stitch={timings['stitch_tensors']:.1f}ms, "
                f"cache={timings['cache_records']:.1f}ms)"
            )

        except Exception as e:
            logger.error(f"Step {step_idx} background processing failed: {e}", exc_info=True)
            raise

    def _full_tokenization(
        self,
        obs_messages_list: List[List[Dict]],
    ) -> DataProto:
        """
        Full tokenization with processor() and get_rope_index().

        Uses ThreadPoolExecutor with high worker count. The HuggingFace processor
        uses native code (C++/Pillow) that releases the GIL, enabling true parallelism
        even with threads.

        Args:
            obs_messages_list: List of obs_messages (already truncated in main thread)

        Returns:
            DataProto with full tokenization (input_ids, attention_mask, position_ids)
        """
        if not obs_messages_list:
            return None

        num_samples = len(obs_messages_list)

        # Create dataset with fast_rollout=False (FULL tokenization)
        dataset = OSWorldDataset(
            obs_messages_list,
            tokenizer=self.tokenizer,
            processor=self.processor,
            max_prompt_length=self.config.data.max_prompt_length,
            truncation="right",
            format_prompt=self.config.data.format_prompt,
            max_pixels=self.config.data.max_pixels,
            min_pixels=self.config.data.min_pixels,
            fast_rollout=False,  # FULL tokenization!
            enable_dynamic_padding=self.config.worker.rollout.enable_dynamic_padding,
        )

        # Determine optimal worker count
        # HuggingFace processor uses ~16 internal threads per call (torch/numpy)
        # Optimal workers ≈ CPU cores / internal threads to avoid thread explosion
        # Testing on 96-core machine: 6 workers optimal (96/16=6), 7+ causes contention
        cpu_count = os.cpu_count() or 16
        optimal_workers = max(1, cpu_count // 16)
        num_workers = min(optimal_workers, num_samples)

        def get_dataset_item(index):
            return dataset[index]

        tok_start = time.perf_counter()

        # Process in parallel using ThreadPoolExecutor
        # Native code in processor releases GIL, enabling true parallelism
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            batch_dict_list = list(executor.map(get_dataset_item, range(len(dataset))))

        tok_time = (time.perf_counter() - tok_start) * 1000

        # Collate into DataProto
        collate_start = time.perf_counter()
        batch_dict = collate_fn_dataproto(
            batch_dict_list,
            enable_dynamic_padding=self.config.worker.rollout.enable_dynamic_padding,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        collate_time = (time.perf_counter() - collate_start) * 1000

        logger.info(
            f"Full tokenization: {num_samples} samples, {num_workers} workers, "
            f"tok={tok_time:.1f}ms, collate={collate_time:.1f}ms"
        )

        return DataProto.from_single_dict(batch_dict)

    def _stitch_prompt_response(
        self,
        vllm_batch_full: DataProto,
        response_ids: torch.Tensor,
        meta_info: Dict[str, Any],
    ) -> DataProto:
        """
        Stitch prompt + response tensors in background thread.

        Mirrors the stitching logic from vllm_rollout_spmd.py:generate_sequences()
        (lines 486-568) to produce identical output for step record caching.

        Args:
            vllm_batch_full: Full tokenization result (input_ids, position_ids, attention_mask)
            response_ids: Response token IDs from vLLM minimal mode
            meta_info: Metadata including eos_token_id

        Returns:
            DataProto with stitched tensors (sequence_ids, position_ids, attention_mask, etc.)
        """
        from verl.utils import torch_functional as VF

        # Extract full tokenization tensors
        input_ids = vllm_batch_full.batch["input_ids"]
        attention_mask = vllm_batch_full.batch["attention_mask"]
        position_ids = vllm_batch_full.batch["position_ids"]

        # Get metadata
        eos_token_id = meta_info.get("eos_token_id")
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id

        batch_size = input_ids.size(0)

        # Ensure response_ids is on same device
        response_ids = response_ids.to(input_ids.device)

        # Stitch prompt + response
        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)

        # Compute response_mask (identifies actual vs padding tokens)
        response_mask = VF.get_response_mask(
            response_ids=response_ids,
            eos_token_id=eos_token_id,
            dtype=attention_mask.dtype
        )

        # Get actual response lengths
        actual_response_lengths = response_mask.sum(dim=-1)  # (batch_size,)
        response_length = response_ids.size(1)

        # Compute response position_ids
        # Initialize with 1s (for padding positions)
        if position_ids.dim() == 3:  # qwen2vl mrope (3D position IDs)
            response_position_ids = torch.ones(
                batch_size, 3, response_length,
                dtype=position_ids.dtype, device=position_ids.device
            )
        else:  # Standard 2D position IDs
            response_position_ids = torch.ones(
                batch_size, response_length,
                dtype=position_ids.dtype, device=position_ids.device
            )

        # Compute incremental positions only for actual tokens (non-padding)
        for b in range(batch_size):
            actual_len = int(actual_response_lengths[b].item())
            if actual_len > 0:
                delta = torch.arange(1, actual_len + 1, device=position_ids.device)
                if position_ids.dim() == 3:  # qwen2vl mrope
                    last_pos = position_ids[b, :, -1]  # (3,)
                    # Expand last_pos and add delta for actual tokens only
                    response_position_ids[b, :, :actual_len] = last_pos.unsqueeze(-1) + delta.unsqueeze(0)
                else:
                    last_pos = position_ids[b, -1]  # scalar
                    response_position_ids[b, :actual_len] = last_pos + delta

        # Stitch position_ids
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        # Stitch attention_mask
        attention_mask = torch.cat([attention_mask, response_mask], dim=-1)

        # Create stitched batch dict (matches vllm_rollout_spmd.py output structure)
        batch_dict = {
            "prompts": input_ids,                    # Original prompt
            "responses": response_ids,               # Response only
            "input_ids": sequence_ids,               # Stitched: prompt + response
            "attention_mask": attention_mask,        # Stitched attention mask
            "response_mask": response_mask,          # Response mask
            "position_ids": position_ids,            # Stitched position IDs
        }

        # Create DataProto
        from tensordict import TensorDict
        return DataProto(
            batch=TensorDict(batch_dict, batch_size=batch_size),
            non_tensor_batch=vllm_batch_full.non_tensor_batch,
            meta_info=meta_info
        )

    def _cache_step_records(
        self,
        step_idx: int,
        valid_env_idx: List[int],
        cleaned_action_batch: DataProto,
        obs_messages_list: Optional[List[List[Dict]]] = None,  # For storing obs_messages
    ):
        """
        Cache step records using stitched batch output.

        This mirrors the logic in RolloutService._cache_step_record_slices.

        Args:
            step_idx: Step index
            valid_env_idx: Valid environment indices
            cleaned_action_batch: Stitched batch with tensors and multimodal inputs
            obs_messages_list: List of obs_messages for each environment
        """
        if cleaned_action_batch is None or cleaned_action_batch.batch is None:
            logger.warning(f"Step {step_idx}: cleaned_action_batch is None, skipping cache")
            return

        action_tensors = cleaned_action_batch.batch
        multimodal_inputs = cleaned_action_batch.non_tensor_batch.get("multi_modal_inputs") if cleaned_action_batch.non_tensor_batch else None

        records_added = 0
        total_response_tokens = 0

        for local_idx, env_idx in enumerate(valid_env_idx):
            if env_idx >= len(self.step_records_map):
                continue

            record: Dict[str, Any] = {}

            # Extract stitched tensors from action_batch_output
            stitched_input_ids = action_tensors.get("input_ids")
            stitched_attention = action_tensors.get("attention_mask")
            stitched_position_ids = action_tensors.get("position_ids")
            responses_tensor = action_tensors["responses"]

            if stitched_input_ids is None or stitched_attention is None:
                continue

            # Extract tensors for this index
            stitched_input_ids = stitched_input_ids[local_idx].detach().cpu()
            stitched_attention = stitched_attention[local_idx].detach().cpu()
            responses_tensor = responses_tensor[local_idx].detach().cpu()

            # Get response_mask
            assert "response_mask" in action_tensors.keys(), "response_mask must be present"
            response_mask = action_tensors["response_mask"][local_idx].detach().cpu()
            response_length = int(response_mask.sum().item())

            if response_length <= 0:
                continue

            # Derive prompt length
            action_attention = action_tensors.get("attention_mask")
            if action_attention is None:
                continue
            action_attention = action_attention[local_idx].detach().cpu()
            prompt_length = int(action_attention.sum().item()) - response_length

            # Total valid length
            total_valid_length = prompt_length + response_length

            # LEFT-TRIM: remove leading prompt left-padding
            nonzero_indices = (action_attention > 0).nonzero(as_tuple=False)
            start_idx = int(nonzero_indices[0].item()) if nonzero_indices.numel() > 0 else 0
            end_idx = start_idx + total_valid_length

            # Apply trim to all stitched tensors
            stitched_input_ids = stitched_input_ids[..., start_idx:end_idx]
            stitched_attention = stitched_attention[..., start_idx:end_idx]

            if stitched_position_ids is not None:
                stitched_position_ids = stitched_position_ids[local_idx].detach().cpu()
                stitched_position_ids = stitched_position_ids[..., start_idx:end_idx]

            # Create stitched tensors
            stitched_responses = stitched_input_ids.clone()

            # response_mask: left-padded with zeros for prompt
            prompt_mask_zeros = torch.zeros(prompt_length, dtype=response_mask.dtype)
            response_mask_trimmed = response_mask[..., :response_length]
            stitched_response_mask = torch.cat([prompt_mask_zeros, response_mask_trimmed], dim=-1)

            # Create labels
            prompt_labels = torch.full((prompt_length,), -100, dtype=torch.long)
            response_labels = responses_tensor[..., :response_length]
            stitched_labels = torch.cat([prompt_labels, response_labels], dim=-1)

            # Build record
            record_length = prompt_length + response_length
            record["prompt_length"] = prompt_length
            record["record_length"] = record_length
            record["input_ids"] = stitched_input_ids
            record["attention_mask"] = stitched_attention
            record["labels"] = stitched_labels
            if stitched_position_ids is not None:
                record["position_ids"] = stitched_position_ids
            record["responses"] = stitched_responses
            record["response_mask"] = stitched_response_mask
            record["response_length"] = response_length
            total_response_tokens += response_length

            # Add multimodal inputs
            if multimodal_inputs is not None and local_idx < len(multimodal_inputs):
                mm_input = multimodal_inputs[local_idx]
                if isinstance(mm_input, dict):
                    record_mm = {}
                    for key, value in mm_input.items():
                        if isinstance(value, torch.Tensor):
                            record_mm[key] = value.detach().cpu()
                        else:
                            record_mm[key] = copy.deepcopy(value)
                    record["multi_modal_inputs"] = record_mm

            # Store obs_messages for progress evaluation
            # OPTIMIZATION: Use shallow copy instead of deep copy
            # obs_messages already went through shallow_copy in submit_step_for_processing
            # We store a reference here since the data won't be mutated and
            # PIL images are already handled via shallow copy
            if obs_messages_list is not None and local_idx < len(obs_messages_list):
                obs_messages = obs_messages_list[local_idx]
                if obs_messages is not None:
                    # Use shallow copy to avoid expensive PIL image deep copy
                    record["obs_messages"] = shallow_copy_messages_list(obs_messages)

            # Append to shared container
            self.step_records_map[env_idx].append(record)
            records_added += 1

        if records_added:
            logger.info(
                f"Step {step_idx}: Cached {records_added} records "
                f"({total_response_tokens} tokens) across {len(valid_env_idx)} envs"
            )

    def _deep_copy_dataproto(self, data: DataProto) -> DataProto:
        """
        Deep copy DataProto to avoid race conditions.

        Main thread may modify data in next step, so we need deep copy.

        Args:
            data: DataProto to copy

        Returns:
            Deep copied DataProto
        """
        # Copy tensors (detach + clone)
        batch_copy = {}
        for key, tensor in data.batch.items():
            if isinstance(tensor, torch.Tensor):
                batch_copy[key] = tensor.detach().clone()
            else:
                batch_copy[key] = copy.deepcopy(tensor)

        # Copy non-tensor batch
        non_tensor_copy = {}
        for key, value in data.non_tensor_batch.items():
            non_tensor_copy[key] = copy.deepcopy(value)

        # Copy meta_info
        meta_copy = copy.deepcopy(data.meta_info) if data.meta_info else {}

        return DataProto(
            batch=TensorDict(batch_copy, batch_size=data.batch_size),
            non_tensor_batch=non_tensor_copy,
            meta_info=meta_copy,
        )

    def poll_completed_records(self) -> List[int]:
        """
        Non-blocking poll: collect any completed step records.

        Returns:
            List of completed step indices
        """
        completed_steps = []

        for step_idx, future in list(self.pending_futures.items()):
            if future.done():
                try:
                    future.result()  # Raise exception if failed
                    completed_steps.append(step_idx)
                    del self.pending_futures[step_idx]
                except Exception as e:
                    logger.error(f"Step {step_idx} processing failed: {e}", exc_info=True)
                    del self.pending_futures[step_idx]

        return completed_steps

    def wait_for_step(self, step_idx: int):
        """
        Blocking wait for a specific step to complete.

        This creates a synchronization barrier - the main thread will block
        until this step's background processing is finished.

        Args:
            step_idx: Step index to wait for
        """
        if step_idx not in self.pending_futures:
            logger.debug(f"Step {step_idx} not in pending futures, already completed or never submitted")
            return

        future = self.pending_futures[step_idx]
        try:
            future.result()  # Blocking wait
            logger.debug(f"Step {step_idx} background processing completed")
        except Exception as e:
            logger.error(f"Step {step_idx} failed during wait_for_step: {e}", exc_info=True)
        finally:
            # Remove from pending regardless of success/failure
            del self.pending_futures[step_idx]

    def wait_all(self):
        """
        Blocking wait: ensure all pending step records are processed.

        Called at end of rollout loop before organizing batch.
        """
        if not self.pending_futures:
            logger.info("wait_all: No pending futures to wait for")
            return

        wait_start = time.perf_counter()
        pending_count = len(self.pending_futures)
        logger.info(f"wait_all: Waiting for {pending_count} pending step records...")

        for step_idx in sorted(self.pending_futures.keys()):
            future = self.pending_futures[step_idx]
            try:
                future.result()  # Blocking wait
                logger.debug(f"Step {step_idx} completed")
            except Exception as e:
                logger.error(f"Step {step_idx} failed during wait_all: {e}", exc_info=True)

        self.pending_futures.clear()
        wait_time = (time.perf_counter() - wait_start) * 1000
        logger.info(
            f"wait_all: All {pending_count} step records processed in {wait_time:.1f}ms "
            f"(avg {wait_time/pending_count:.1f}ms/step)"
        )

    def shutdown(self):
        """Cleanup executor."""
        self.executor.shutdown(wait=True)
        logger.info("AsyncStepRecordProcessor shutdown complete")
