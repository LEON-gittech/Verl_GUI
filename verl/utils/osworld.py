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

import time
import copy
import json
import random
import math
import os
from io import BytesIO
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from PIL.Image import Image as ImageObject
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from qwen_vl_utils import process_vision_info

from ..models.transformers.qwen2_vl import get_rope_index
from . import torch_functional as VF

DEFAULT_IM_START_TOKEN = "<|im_start|>"
DEFAULT_IM_END_TOKEN = "<|im_end|>"
DEFAULT_IMAGE_TOKEN = "<|image_pad|>"
DEFAULT_VIDEO_TOKEN = "<|video_pad|>"
LLAVA_IMAGE_TOKEN = "<image>"
LLAVA_VIDEO_TOKEN = "<video>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"

SYSTEM_MESSAGE = "You are a helpful assistant."

def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    return features

def collate_fn_dataproto(features: List[Dict[str, Any]], enable_dynamic_padding: bool = False, pad_token_id: int = 0) -> Dict[str, Any]:
    from . import torch_functional as VF
    
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    if enable_dynamic_padding:
        # Dynamic padding - align with fixed padding logic from postprocess_data
        # Directly use dynamic_pad_sequences for each key with appropriate padding values

        # Handle input_ids with pad_token_id (left padding)
        if "input_ids" in tensors:
            tensors["input_ids"] = VF.dynamic_pad_sequences(
                tensors["input_ids"],
                pad_token_id=pad_token_id,
                left_pad=True
            )

        # Handle attention_mask with 0 (left padding)
        if "attention_mask" in tensors:
            tensors["attention_mask"] = VF.dynamic_pad_sequences(
                tensors["attention_mask"],
                pad_token_id=0,
                left_pad=True
            )

        # Handle position_ids with 1 (left padding) - consistent with Qwen2-VL design
        if "position_ids" in tensors:
            tensors["position_ids"] = VF.dynamic_pad_sequences(
                tensors["position_ids"],
                pad_token_id=1,  # Padding tokens must have position ID = 1, not 0
                left_pad=True
            )

        # Handle labels with -100 (left padding, same as fixed mode)
        if "labels" in tensors:
            tensors["labels"] = VF.dynamic_pad_sequences(
                tensors["labels"],
                pad_token_id=-100,  # Critical: labels must use -100, not pad_token_id
                left_pad=True
            )

        # Handle any other tensor keys not explicitly handled above
        for key, value in tensors.items():
            if key not in ["input_ids", "attention_mask", "position_ids", "labels"]:
                print(f"dynamic padding key {key}")
                tensors[key] = torch.stack(value, dim=0)

    else:
        # Original behavior: direct stacking
        for key, value in tensors.items():
            tensors[key] = torch.stack(value, dim=0)

    for key, value in non_tensors.items():
        non_tensors[key] = np.array(value, dtype=object)

    return {**tensors, **non_tensors}


def collate_fn_fake(features_list):
    features = []
    for f in features_list:
        features.extend(f)

    tensors = defaultdict(list)
    non_tensors = defaultdict(list)
    for feature in features:
        for key, value in feature.items():
            if isinstance(value, torch.Tensor):
                tensors[key].append(value)
            else:
                non_tensors[key].append(value)

    for key, value in tensors.items():
        tensors[key] = torch.stack(value, dim=0)

    for key, value in non_tensors.items():
        non_tensors[key] = np.array(value, dtype=object)

    return {**tensors, **non_tensors}


class ImageProcessMixin:
    max_pixels: int
    min_pixels: int

    def process_image(self, image: Union[Dict[str, Any], ImageObject]) -> ImageObject:
        if isinstance(image, dict):
            image = Image.open(BytesIO(image["bytes"]))
        elif isinstance(image, bytes):
            image = Image.open(BytesIO(image))
        elif isinstance(image, str):
            image = Image.open(image)

        if (image.width * image.height) > self.max_pixels:
            resize_factor = math.sqrt(self.max_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))

        if (image.width * image.height) < self.min_pixels:
            resize_factor = math.sqrt(self.min_pixels / (image.width * image.height))
            width, height = int(image.width * resize_factor), int(image.height * resize_factor)
            image = image.resize((width, height))

        if image.mode != "RGB":
            image = image.convert("RGB")

        return image


class OSWorldTaskConfigDataset(Dataset):
    """
    Dataset for OSWorld task configs with epoch-based solved task filtering.

    Filtering Logic:
    - Solved tasks are marked via mark_task_solved() but NOT immediately excluded
    - Exclusions are applied at epoch boundaries via apply_epoch_exclusions()
    - This allows solved tasks to still appear in the current epoch
    """

    def __init__(
        self,
        data_path: str,
        examples_dir: str = "examples",
    ):
        self.data_path = data_path
        self.examples_dir = examples_dir

        with open(data_path, "r") as f:
            task_configs = json.load(f)

        # Store all tasks (immutable after init)
        self._all_tasks = []
        for domain, task_config_list in task_configs.items():
            for task_id in task_config_list:
                self._all_tasks.append((domain, task_id))

        # Epoch-based filtering: pending_exclusions accumulates solved task_ids
        # active_indices is rebuilt only at epoch boundaries
        self.pending_exclusions: set = set()
        self.active_indices: list = None
        self._rebuild_active_indices()

        print(f"Loaded {len(self._all_tasks)} total tasks, {len(self.active_indices)} active from {examples_dir}/ subdirectory.")

    def _rebuild_active_indices(self):
        """Rebuild active_indices by filtering out pending_exclusions."""
        if not self.pending_exclusions:
            self.active_indices = list(range(len(self._all_tasks)))
        else:
            self.active_indices = [
                i for i, (domain, task_id) in enumerate(self._all_tasks)
                if task_id not in self.pending_exclusions
            ]

    def mark_task_solved(self, task_id: str):
        """
        Mark a task as solved. It will be excluded at the next epoch boundary.

        Args:
            task_id: The task ID to mark as solved
        """
        self.pending_exclusions.add(task_id)

    def apply_epoch_exclusions(self):
        """
        Apply all pending exclusions at epoch boundary.
        Call this when starting a new epoch to rebuild active_indices.
        """
        old_count = len(self.active_indices)
        self._rebuild_active_indices()
        new_count = len(self.active_indices)
        print(f"[TaskFilter] Epoch exclusions applied: {old_count} -> {new_count} tasks ({len(self.pending_exclusions)} total excluded)")

    def get_unapplied_exclusion_count(self) -> int:
        """Return the number of exclusions not yet applied to active_indices."""
        current_excluded = len(self._all_tasks) - len(self.active_indices)
        return len(self.pending_exclusions) - current_excluded

    def get_active_task_count(self) -> int:
        """Return the number of active (non-excluded) tasks."""
        return len(self.active_indices)

    def get_total_task_count(self) -> int:
        """Return the total number of tasks (including excluded)."""
        return len(self._all_tasks)

    def get_filtering_state(self) -> dict:
        """
        Get the current filtering state for checkpoint serialization.

        Returns:
            dict containing:
            - pending_exclusions: Set of task IDs marked for exclusion
            - applied_exclusion_count: Number of exclusions currently applied to active_indices
        """
        applied_count = len(self._all_tasks) - len(self.active_indices)
        return {
            "pending_exclusions": list(self.pending_exclusions),
            "applied_exclusion_count": applied_count,
        }

    def restore_filtering_state(self, state: dict) -> None:
        """
        Restore filtering state from a checkpoint.

        This method carefully restores the exact state of exclusions:
        - Restores pending_exclusions set
        - Rebuilds active_indices to match the saved applied_exclusion_count

        Args:
            state: dict from get_filtering_state()
        """
        # Restore pending exclusions
        self.pending_exclusions = set(state.get("pending_exclusions", []))
        saved_applied_count = state.get("applied_exclusion_count", 0)

        if saved_applied_count == 0:
            # No exclusions were applied at save time - reset to all tasks
            self.active_indices = list(range(len(self._all_tasks)))
        elif saved_applied_count == len(self.pending_exclusions):
            # All pending exclusions were applied at save time
            self._rebuild_active_indices()
        else:
            # Partial application: need to apply only the first N exclusions
            # This is a rare edge case - for simplicity, we apply all pending exclusions
            # and log a warning since the exact order may not be preserved
            self._rebuild_active_indices()
            actual_applied = len(self._all_tasks) - len(self.active_indices)
            if actual_applied != saved_applied_count:
                print(f"[TaskFilter] Warning: restored {actual_applied} exclusions, "
                      f"saved state had {saved_applied_count}. This may cause minor position drift.")

        print(f"[TaskFilter] Restored filtering state: {len(self.pending_exclusions)} pending, "
              f"{len(self._all_tasks) - len(self.active_indices)} applied")

    def __len__(self):
        return len(self.active_indices)

    def __getitem__(self, index):
        real_idx = self.active_indices[index]
        domain, task_id = self._all_tasks[real_idx]

        base_path = os.path.dirname(self.data_path)
        task_file_path = os.path.join(base_path, self.examples_dir, domain, task_id + '.json')

        try:
            with open(task_file_path, "r") as f:
                task_config = json.load(f)
            
            task_config['domain'] = domain
            task_config['id'] = task_id
            task_config["task_id"] = task_id

            return task_config
        except Exception as e:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"!!! CRITICAL DATALOADER ERROR at index {index} !!!")
            print(f"!!! Failed to load or parse task file: {task_file_path}")
            print(f"!!! Error: {e}")
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            # Raising the exception will cause the worker to crash, 
            # and hopefully, the main process will report it.
            raise e


class OSWorldDataset(Dataset, ImageProcessMixin):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        messages,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        max_prompt_length: int = 1024,
        truncation: str = "error",
        format_prompt: str = None,
        max_pixels: int = None,
        min_pixels: int = None,
        fast_rollout: bool = False,
        enable_dynamic_padding: bool = True,
    ):
        self.messages = messages
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.format_prompt = format_prompt
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.fast_rollout = fast_rollout
        self.enable_dynamic_padding = enable_dynamic_padding

        # Log input padding mode for consistency with vLLM response padding logs
        padding_mode = "dynamic" if enable_dynamic_padding else "fixed"
        if not fast_rollout:  # Only log once during full rollout, not during fast rollout
            print(f"Input padding mode: {padding_mode}")
            if enable_dynamic_padding:
                print(f"Note: Using dynamic input padding - significantly reduces token waste compared to fixed padding")

    def __len__(self):
        return len(self.messages)
    
    
    def __getitem__(self, index):
        message = self.messages[index]

        tokenizer = self.tokenizer
        processor = self.processor
        
        prompt = processor.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
        )

        image_inputs, video_inputs, video_kwargs = process_vision_info(
                message, return_video_kwargs=True)

        # Images already resized by env_worker._resize_and_encode_screenshot()
        # process_vision_info returns PIL Images that are already at correct dimensions

        row_dict = dict()
        row_dict["multi_modal_data"] = {"image": image_inputs} # [PIL.Image, ...]

        if not self.fast_rollout: 
            # Multi-turn conversation tokenization
            model_inputs = processor(image_inputs, [prompt], add_special_tokens=False, return_tensors="pt")
        
            input_ids = model_inputs.pop('input_ids')[0]
            attention_mask = model_inputs.pop('attention_mask')[0]

            row_dict["multi_modal_inputs"] = dict(model_inputs)
            
            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs["image_grid_thw"],
                attention_mask=attention_mask,
            )  # (3, seq_length)
        else:
            # to make sure dataproto can be created
            input_ids = torch.zeros((0,), dtype=torch.int64) 
            attention_mask = torch.zeros((0,), dtype=torch.int64)
            position_ids = torch.zeros((3, 0), dtype=torch.int64)
            row_dict['multi_modal_inputs'] = dict()

        if not self.enable_dynamic_padding:
            # Original behavior: pad to fixed max_prompt_length
            input_ids, attention_mask, position_ids = VF.postprocess_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.truncation,
            )
        else:
            # Dynamic behavior: skip padding, return original length tensors
            # Padding will be done dynamically in collate_fn_dataproto
            pass

        row_dict["input_ids"] = input_ids
        row_dict["attention_mask"] = attention_mask
        row_dict["position_ids"] = position_ids
        row_dict["raw_prompt_ids"] = self.tokenizer.encode(prompt, add_special_tokens=False)
        return row_dict

import ray
@ray.remote(num_cpus=1)
class GRPODatasetProcessor:
    def __init__(self, procosser, tokenizer, max_prompt_length=65000, truncation="right"):
        self.processor = procosser
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation

    def load_content(self, content):
        if isinstance(content, str):
            return content
        
        if isinstance(content, list):
            return ''.join([self.load_content(c) for c in content])

        if isinstance(content, dict):
            if "text" in content:
                return content["text"]
            elif "image" in content:
                return "<|vision_start|><|image_pad|><|vision_end|>"
        
        raise ValueError(f"Unknown content type: {content}")

    def process(self, message, post_process=True):
        tokenizer = self.tokenizer
        processor = self.processor

        # get images from message
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            message, return_video_kwargs=True)
        
        if image_inputs is not None and len(image_inputs) >= 1:
            input_ids = []
            labels = []
            attention_mask = []

            prompts = []
            image_count = 0

            pixel_values = []
            image_grid_thw = []
            for turn_idx, msg in enumerate(message):
                role = msg['role']
                content = self.load_content(msg['content'])
                prompt = f'<|im_start|>{role}\n' + content + '<|im_end|>\n'
                prompts.append(prompt)

                cur_image_num = prompt.count("<|image_pad|>")                
                if cur_image_num > 0:
                    result = processor(image_inputs[image_count:image_count+cur_image_num], [prompt], add_special_tokens=False, return_tensors="pt")
                    image_count += cur_image_num
                else:
                    result = processor(None, [prompt], add_special_tokens=False, return_tensors="pt")
                
                cur_input_ids = result.pop('input_ids')[0]
                cur_attention_mask = result.pop('attention_mask')[0]
                if 'pixel_values' in result: # 10764, 1176
                    pixel_values.append(result["pixel_values"])
                if 'image_grid_thw' in result:
                    image_grid_thw.append(result["image_grid_thw"])
                

                input_ids.append(cur_input_ids)
                attention_mask.append(cur_attention_mask)
                if role in ["system", "user"]:
                    labels.append(torch.full_like(cur_input_ids, -100))
                else:
                    labels.append(cur_input_ids)

            input_ids = torch.cat(input_ids, dim=0)
            labels = torch.cat(labels, dim=0)
            attention_mask = torch.cat(attention_mask, dim=0)

            pixel_values = torch.cat(pixel_values, dim=0) if len(pixel_values) > 0 else None
            image_grid_thw = torch.cat(image_grid_thw, dim=0) if len(image_grid_thw) > 0 else None

            model_inputs = {
                'pixel_values': pixel_values,
                'image_grid_thw': image_grid_thw,
            }

            # pixel_values: (53820, 1176)
            # image_grid_thw: (5, 3)  [1, 78, 138]
            # prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
            # result_old = processor(image_inputs, [prompt], add_special_tokens=False, return_tensors="pt")
            # prompts_cat = ''.join(prompts)
            # print(prompt == prompts_cat)
            # breakpoint()

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs["image_grid_thw"],
                attention_mask=attention_mask,
            )
        else:
            input_ids = torch.zeros((0,), dtype=torch.int64)
            labels = torch.full((0,), IGNORE_INDEX, dtype=torch.int64)
            attention_mask = torch.zeros((0,), dtype=torch.int64)
            position_ids = torch.zeros((3, 0), dtype=torch.int64)
            model_inputs = dict()

        if post_process:
            input_ids, attention_mask, position_ids, labels = VF.postprocess_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.truncation,
                labels=labels
            )
        row_dict = dict()
        row_dict["input_ids"] = input_ids
        row_dict["labels"] = labels
        row_dict["attention_mask"] = attention_mask
        row_dict["position_ids"] = position_ids
        row_dict["multi_modal_inputs"] = model_inputs
        return row_dict
        # return input_ids, labels, attention_mask, position_ids, model_inputs


class OSWorldGRPODataset(ImageProcessMixin):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        messages,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
        max_prompt_length: int = 1024,
        truncation: str = "error",
        format_prompt: str = None,
        max_pixels: int = None,
        min_pixels: int = None,
    ):
        self.messages = messages
        self.tokenizer = tokenizer
        self.processor = processor
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.format_prompt = format_prompt
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels

    def __len__(self):
        return len(self.messages)
    
    
    def load_content(self, content):
        if isinstance(content, str):
            return content
        
        if isinstance(content, list):
            return ''.join([self.load_content(c) for c in content])

        if isinstance(content, dict):
            if "text" in content:
                return content["text"]
            elif "image" in content:
                return "<|vision_start|><|image_pad|><|vision_end|>"
        
        raise ValueError(f"Unknown content type: {content}")


    def __getitem__(self, index):
        message = copy.deepcopy(self.messages[index])

        tokenizer = self.tokenizer
        processor = self.processor
        
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            message, return_video_kwargs=True)

        
        # prompt = processor.apply_chat_template(
        #         message,
        #         tokenize=False,
        #         add_generation_prompt=False,
        #     )
        
        if image_inputs is not None and len(image_inputs) >= 1:
            input_ids = []
            labels = []
            attention_mask = []

            prompts = []
            image_count = 0

            pixel_values = []
            image_grid_thw = []
            for turn_idx, msg in enumerate(message):
                role = msg['role']
                content = self.load_content(msg['content'])
                prompt = f'<|im_start|>{role}\n' + content + '<|im_end|>\n'
                prompts.append(prompt)

                cur_image_num = prompt.count("<|image_pad|>")                
                if cur_image_num > 0:
                    result = processor(image_inputs[image_count:image_count+cur_image_num], [prompt], add_special_tokens=False, return_tensors="pt")
                    image_count += cur_image_num
                else:
                    result = processor(None, [prompt], add_special_tokens=False, return_tensors="pt")
                
                cur_input_ids = result.pop('input_ids')[0]
                cur_attention_mask = result.pop('attention_mask')[0]
                if 'pixel_values' in result: # 10764, 1176
                    pixel_values.append(result["pixel_values"])
                if 'image_grid_thw' in result:
                    image_grid_thw.append(result["image_grid_thw"])
                

                input_ids.append(cur_input_ids)
                attention_mask.append(cur_attention_mask)
                if role in ["system", "user"]:
                    labels.append(torch.full_like(cur_input_ids, -100))
                else:
                    labels.append(cur_input_ids)

            input_ids = torch.cat(input_ids, dim=0)
            labels = torch.cat(labels, dim=0)
            attention_mask = torch.cat(attention_mask, dim=0)

            pixel_values = torch.cat(pixel_values, dim=0) if len(pixel_values) > 0 else None
            image_grid_thw = torch.cat(image_grid_thw, dim=0) if len(image_grid_thw) > 0 else None

            model_inputs = {
                'pixel_values': pixel_values,
                'image_grid_thw': image_grid_thw,
            }

            # pixel_values: (53820, 1176)
            # image_grid_thw: (5, 3)  [1, 78, 138]
            # prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
            # result_old = processor(image_inputs, [prompt], add_special_tokens=False, return_tensors="pt")
            # prompts_cat = ''.join(prompts)
            # print(prompt == prompts_cat)
            # breakpoint()

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=model_inputs["image_grid_thw"],
                attention_mask=attention_mask,
            )
        else:
            input_ids = torch.zeros((0,), dtype=torch.int64)
            labels = torch.full((0,), IGNORE_INDEX, dtype=torch.int64)
            attention_mask = torch.zeros((0,), dtype=torch.int64)
            position_ids = torch.zeros((3, 0), dtype=torch.int64)
            model_inputs = dict()


        input_ids, attention_mask, position_ids, labels = VF.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
            labels=labels
        )
        row_dict = dict()
        row_dict["input_ids"] = input_ids
        row_dict["labels"] = labels
        row_dict["attention_mask"] = attention_mask
        row_dict["position_ids"] = position_ids
        row_dict["multi_modal_inputs"] = model_inputs
        return row_dict
