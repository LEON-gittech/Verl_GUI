#!/usr/bin/env python3
"""
Build SFT dataset from converted traces for dual purposes:
1. SFT baseline training
2. Step-GRPO trace replacement (when agent rollouts fail)

This script constructs supervised fine-tuning data by:
1. Loading converted traces from JSONL files
2. Building conversation history matching rollout cluster format
3. Tokenizing inputs with Qwen2-VL processor
4. Saving tokenized samples for efficient training

Dataset Modes (--dataset_mode):
- "sft" (default): Generate SFT baseline dataset
  * Shared keys: input_ids, attention_mask, labels, position_ids, vision inputs
  * SFT-specific: loss_mask (for loss computation)
  * Use case: Supervised fine-tuning baseline experiments

- "step_grpo": Generate step-GRPO trace replacement dataset
  * Shared keys: input_ids, attention_mask, labels, position_ids, vision inputs, loss_mask
  * Step-GRPO-specific: response_mask, responses, rewards (all set to 1.0 for expert traces)
  * Use case: Dual-loop training with trace replacement when agent rollouts fail

Optimizations:
- Parallel processing: Uses ProcessPoolExecutor to process multiple traces concurrently
- Shared tokenizer: Each worker initializes tokenizer ONCE (not per trace) for efficiency
- Pre-check skipping: Skips entire traces if all files exist (avoids expensive operations)
- Direct I/O: Workers save samples directly to disk to avoid synchronization bottlenecks
- Default: 8 workers (configurable with --num_workers)

Resume capability:
- By default, skips steps that already have output files (incremental processing)
- Use --overwrite to reprocess all traces regardless of existing files

Example usage:
  # SFT baseline dataset (traditional with pixel_values)
  python scripts/build_dataset_from_traces.py \
    --model_name_or_path Qwen/Qwen2-VL-7B-Instruct \
    --output_dir data/sft_dataset \
    --dataset_mode sft

  # Step-GRPO trace replacement dataset (traditional with pixel_values)
  python scripts/build_dataset_from_traces.py \
    --model_name_or_path Qwen/Qwen2-VL-7B-Instruct \
    --output_dir data/step_grpo_traces \
    --dataset_mode step_grpo

  # Step-GRPO with reconstruction mode (saves obs_messages, 98% storage reduction)
  python scripts/build_dataset_from_traces.py \
    --model_name_or_path Qwen/Qwen2-VL-7B-Instruct \
    --output_dir data/step_grpo_traces_reconstruction \
    --dataset_mode step_grpo \
    --save_obs_messages

  # Step-GRPO with plan injection mode (removes injected plan from step 0)
  python scripts/build_dataset_from_traces.py \
    --model_name_or_path Qwen/Qwen2-VL-7B-Instruct \
    --output_dir data/step_grpo_traces_plan_injection \
    --dataset_mode step_grpo \
    --save_obs_messages \
    --plan_injection
"""

import argparse
import base64
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import position_ids computation from verl
from verl.models.transformers.qwen2_vl import get_rope_index

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Exact system prompt from env_worker.py (uitars_system_prompt)
UITARS_SYSTEM_PROMPT = """You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
```
Thought: ...
Action: ...
```

## Action Space

click(start_box='<|box_start|>(x1,y1)<|box_end|>')
left_double(start_box='<|box_start|>(x1,y1)<|box_end|>')
right_single(start_box='<|box_start|>(x1,y1)<|box_end|>')
drag(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x3,y3)<|box_end|>')
hotkey(key='')
type(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the content in normal python string format. If you want to submit your input, use \\n at the end of content.
scroll(start_box='<|box_start|>(x1,y1)<|box_end|>', direction='down or up or right or left')
wait() #Sleep for 5s and take a screenshot to check for any changes.
finished(content='xxx') # Use escape characters \\', \\", and \\n in content part to ensure we can parse the content in normal python string format.

## Note
- Use English in `Thought` and `Action` part.
- Write a small plan and finally summarize your next action (with its target element) in one sentence in `Thought` part.

## User Instruction
{instruction}
"""


class TraceLoader:
    """Load traces from JSONL files and map to screenshots."""

    def __init__(self, jsonl_root: str, screenshot_root: str):
        self.jsonl_root = Path(jsonl_root)
        self.screenshot_root = Path(screenshot_root)

    def discover_all_traces(self) -> List[Tuple[str, str]]:
        """
        Discover all trace files under `{jsonl_root}/{domain}/`.

        Supports both:
        1. `{jsonl_root}/{domain}/{task_id}.jsonl` (converted JSONL layout)
        2. `{jsonl_root}/{domain}/{task_id}/traj.jsonl` (direct OSWorld self-roll layout;
           when `result.txt` is present in `{task_id}/`, only successful traces with score > 0
           are included)

        Returns:
            List of (domain, task_id) tuples
        """
        traces = []
        seen = set()
        for domain_dir in sorted(self.jsonl_root.iterdir()):
            if not domain_dir.is_dir():
                continue

            domain = domain_dir.name
            for jsonl_file in sorted(domain_dir.glob("*.jsonl")):
                task_id = jsonl_file.stem
                traces.append((domain, task_id))
                seen.add((domain, task_id))

            for sub_dir in sorted(domain_dir.iterdir()):
                if not sub_dir.is_dir():
                    continue
                task_id = sub_dir.name
                if (domain, task_id) in seen:
                    continue
                traj_file = sub_dir / "traj.jsonl"
                if not traj_file.exists():
                    continue
                result_file = sub_dir / "result.txt"
                if result_file.exists():
                    try:
                        score = float(result_file.read_text(encoding="utf-8").strip())
                        if score <= 0:
                            continue
                    except ValueError:
                        continue
                traces.append((domain, task_id))
                seen.add((domain, task_id))

        return traces

    def load_trace(self, domain: str, task_id: str) -> Optional[List[Dict]]:
        """
        Load all steps from a trace JSONL file and map to actual screenshot files.

        CRITICAL: Uses listdir() to discover actual screenshot filenames instead of
        relying on step["screenshot_file"], as filenames may have timestamps or
        different formats (e.g., step_0_20250508@180650.png or step_reset_20250508@180650.png).

        Returns:
            List of step dictionaries with screenshot paths resolved
        """
        jsonl_path = self.jsonl_root / domain / f"{task_id}.jsonl"
        is_osworld_traj = False
        if not jsonl_path.exists():
            alt_traj_path = self.jsonl_root / domain / task_id / "traj.jsonl"
            if alt_traj_path.exists():
                jsonl_path = alt_traj_path
                is_osworld_traj = True
            else:
                logger.warning(f"JSONL not found: {jsonl_path}")
                return None

        # First, load all steps from JSONL
        raw_steps = []
        try:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    step = json.loads(line.strip())
                    raw_steps.append(step)
        except Exception as e:
            logger.error(f"Failed to load trace {domain}/{task_id}: {e}")
            return None

        if not raw_steps:
            return None

        # Normalize OSWorld traj.jsonl format (step 0 has action="reset" + instruction;
        # action steps store model output in "response" instead of "prediction")
        if is_osworld_traj or (str(raw_steps[0].get("action", "")).strip().lower() == "reset"):
            base_instruction = ""
            for s in raw_steps:
                if s.get("instruction"):
                    base_instruction = s["instruction"]
                    break
            steps = []
            for s in raw_steps:
                if str(s.get("action", "")).strip().lower() == "reset":
                    continue
                norm = dict(s)
                norm["domain"] = domain
                norm["task_id"] = task_id
                if "instruction" not in norm or not norm["instruction"]:
                    norm["instruction"] = base_instruction
                if "prediction" not in norm and "response" in norm:
                    norm["prediction"] = norm["response"]
                steps.append(norm)
        else:
            steps = []
            for step in raw_steps:
                step["domain"] = domain
                step["task_id"] = task_id
                steps.append(step)

        if not steps:
            return None

        # Now, discover actual screenshot files in the directory
        screenshot_dir = self.screenshot_root / domain / task_id
        if not screenshot_dir.exists():
            logger.warning(f"Screenshot directory not found: {screenshot_dir}")
            return None

        try:
            # Get all PNG files and extract step numbers
            screenshot_files = sorted(screenshot_dir.glob("*.png"))

            def extract_step_number(filepath):
                """Extract step number from filename like 'step_0_20250508@180650.png' or 'step_reset_...'"""
                filename = filepath.name
                parts = filename.split("_")
                if len(parts) >= 2 and parts[0] == "step":
                    if parts[1] == "reset":
                        return 0
                    try:
                        return int(parts[1])
                    except ValueError:
                        return None
                return None

            # Build mapping: step_number -> filepath
            screenshot_map = {}
            for filepath in screenshot_files:
                step_num = extract_step_number(filepath)
                if step_num is not None:
                    screenshot_map[step_num] = str(filepath)

            # Assign screenshot paths to steps
            # CRITICAL: screenshot_N is the INPUT to step N (state BEFORE executing step N's action)
            # - screenshot_0 = initial state (before step 0's action)
            # - screenshot_1 = result after step 0's action (input to step 1)
            # - screenshot_N = result after step N-1's action (input to step N)
            for step_idx, step in enumerate(steps):
                if step_idx in screenshot_map:
                    step["screenshot_path"] = screenshot_map[step_idx]
                else:
                    logger.warning(f"Screenshot not found for step {step_idx} in {domain}/{task_id}")
                    # Missing screenshot means incomplete trace
                    return None

        except Exception as e:
            logger.error(f"Failed to map screenshots for {domain}/{task_id}: {e}")
            return None

        return steps


class ConversationBuilder:
    """Build conversation history matching rollout cluster format."""

    def __init__(self, plan_injection: bool = False):
        self.system_prompt = UITARS_SYSTEM_PROMPT
        self._image_cache = {}  # Cache base64-encoded images indexed by step_idx
        self.plan_injection = plan_injection

    def _remove_injected_plan(self, instruction: str) -> str:
        """
        Remove injected plan from instruction in plan_injection mode.

        The instruction format is:
        <task description>

        1. Step one
        2. Step two
        ...

        We want to keep only the task description (first paragraph).

        Args:
            instruction: Full instruction with injected plan

        Returns:
            Clean instruction without plan
        """
        # Split by double newline to separate paragraphs
        paragraphs = instruction.split("\n\n")

        if len(paragraphs) <= 1:
            # No plan injected, return as-is
            return instruction

        # Keep only the first paragraph (the actual task description)
        # The plan starts from the second paragraph (numbered list)
        clean_instruction = paragraphs[0].strip()

        return clean_instruction

    def preload_images(self, steps: List[Dict]):
        """
        Pre-load and cache all screenshots for a trace.

        Optimization: Load all N screenshots once upfront and cache them in memory.
        This ensures all required images are available before processing starts.

        NOTE: After fixing build_step_input to only use current screenshot (not accumulated),
        this caching provides memory convenience but doesn't reduce disk I/O count:
        - With caching: N disk loads upfront
        - Without caching: N disk loads on-demand
        Both are O(N), but caching simplifies the code and validates all images exist.

        Args:
            steps: All steps in the trace
        """
        self._image_cache.clear()
        for step_idx, step in enumerate(steps):
            self._image_cache[step_idx] = self._load_and_encode_image(step["screenshot_path"])

    def build_step_input(self, steps: List[Dict], current_step_idx: int) -> Dict:
        """
        Build input messages for step t, matching rollout cluster format with sliding window.

        CRITICAL: This matches rollout_service.py with max_history_images (sliding window).
        Each step includes:
        - ALL text history (system, instruction, all assistant responses)
        - ONLY the current screenshot (not accumulated screenshots!)

        Message structure:
        - Step 0: [system, user_instruction, user_screenshot_0]
        - Step N: [system, user_instruction, assistant_0, ..., assistant_N-1, user_screenshot_N]

        This is O(N) instead of O(N²) for image processing!

        Args:
            steps: All steps in trace
            current_step_idx: Index of current step (0-based)

        Returns:
            {
                "messages": List[Dict],
                "ground_truth": str,
                "metadata": Dict
            }
        """
        t = current_step_idx
        instruction = steps[0]["instruction"]

        # Plan injection mode: Remove injected plan from step 0's instruction
        # The plan is the numbered list that appears after the task description
        # Note: We always use steps[0]["instruction"] for all steps, so clean it for ALL steps
        if self.plan_injection:
            instruction = self._remove_injected_plan(instruction)

        # Initialize with base 2 text messages (always present)
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Your are a helpful assistant."}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.system_prompt.format(instruction=instruction)}
                ]
            }
        ]

        # Add text conversation history (NO old screenshots!)
        # This keeps all context but avoids O(N²) image reprocessing
        for i in range(t):
            messages.append({
                "role": "assistant",
                "content": [
                    {"type": "text", "text": steps[i]["prediction"]}
                ]
            })

        # Add ONLY current screenshot (the state for step t)
        # This matches rollout cluster when max_history_images=1 or using sliding window
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": f"data:image/jpeg;base64,{self._get_encoded_image(t)}",
                    "min_pixels": 3136,
                    "max_pixels": 2116800
                }
            ]
        })

        # Ground truth is the prediction at step t
        ground_truth = steps[t]["prediction"]

        return {
            "messages": messages,
            "ground_truth": ground_truth,
            "metadata": {
                "domain": steps[t]["domain"],
                "task_id": steps[t]["task_id"],
                "step_num": steps[t]["step_num"],
                "instruction": instruction,
                "num_history_steps": t,
                "total_steps": len(steps)
            }
        }

    def _get_encoded_image(self, step_idx: int) -> str:
        """Get base64-encoded image from cache by step index."""
        return self._image_cache[step_idx]

    def _load_and_encode_image(self, image_path: str) -> str:
        """Load and base64 encode image (called by preload_images)."""
        image = Image.open(image_path).convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format='JPEG', quality=95)
        return base64.b64encode(buffer.getvalue()).decode('utf-8')


class SFTTokenizer:
    """Tokenize inputs for SFT training and step-GRPO trace replacement."""

    def __init__(self, model_name_or_path: str, max_length: int = 65536, dataset_mode: str = "sft", save_obs_messages: bool = False):
        """
        Initialize tokenizer.

        Args:
            model_name_or_path: Path to model
            max_length: Maximum sequence length
            dataset_mode: Dataset generation mode
                - "sft": Generate only SFT-specific fields (loss_mask)
                - "step_grpo": Generate all fields including step-GRPO fields (response_mask, responses, rewards)
            save_obs_messages: If True, save obs_messages instead of pixel_values (reconstruction mode)
        """
        logger.info(f"Loading tokenizer and processor from {model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            use_fast=True
        )
        self.processor = AutoProcessor.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            use_fast=True
        )
        self.max_length = max_length
        self.dataset_mode = dataset_mode
        self.save_obs_messages = save_obs_messages
        logger.info(f"Dataset mode: {dataset_mode}")
        logger.info(f"Save obs_messages (reconstruction mode): {save_obs_messages}")

    def tokenize_sample(
        self,
        messages: List[Dict],
        ground_truth: str
    ) -> Optional[Dict]:
        """
        Tokenize input messages and ground truth.

        Returns dictionary with:

        **Always generated (core fields)**:
            - input_ids: torch.Tensor [L] - Full sequence tokens
            - attention_mask: torch.Tensor [L] - Attention mask
            - labels: torch.Tensor [L] - Labels (full sequence, no -100)
            - position_ids: torch.Tensor [3, L] - MRoPE 3D position indices
            - loss_mask: torch.Tensor [L] - Binary mask for loss computation (used in both SFT and step-GRPO)

        **Vision inputs (mode-dependent)**:
            If save_obs_messages == False (OLD PATH):
                - pixel_values: torch.Tensor or None - Preprocessed vision inputs
                - image_grid_thw: torch.Tensor or None - Image grid dimensions
            If save_obs_messages == True (NEW PATH - reconstruction mode):
                - obs_messages: List[Dict] - Raw conversation history with base64 images (98% storage reduction)

        **Conditionally generated (mode-dependent)**:
            If dataset_mode == "step_grpo":
                - response_mask: torch.Tensor [L] - Binary mask (0=prompt, 1=response including last token)
                - responses: torch.Tensor [L] - Mirrors input_ids for consistency
                - rewards: torch.Tensor [1] - Scalar reward (1.0 for expert traces)
        """
        try:
            # Import here to match rollout cluster
            from qwen_vl_utils import process_vision_info

            # Extract images from messages
            image_inputs, video_inputs, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )

            # Tokenize prompt (input messages)
            text_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            # Process with images
            if image_inputs:
                prompt_result = self.processor(
                    image_inputs,
                    [text_prompt],
                    add_special_tokens=False,
                    return_tensors="pt"
                )
            else:
                prompt_result = self.processor(
                    None,
                    [text_prompt],
                    add_special_tokens=False,
                    return_tensors="pt"
                )

            prompt_input_ids = prompt_result["input_ids"][0]
            prompt_attention_mask = prompt_result["attention_mask"][0]

            # Tokenize ground truth response
            response_result = self.tokenizer(
                ground_truth,
                add_special_tokens=False,
                return_tensors="pt"
            )
            response_ids = response_result["input_ids"][0]

            # CRITICAL: Append EOS token to response
            # The model needs to learn when to stop generating (predict EOS)
            # Sequence becomes: [prompt tokens] [response tokens] [EOS]
            eos_token_id = self.tokenizer.eos_token_id
            response_ids_with_eos = torch.cat([
                response_ids,
                torch.tensor([eos_token_id], dtype=response_ids.dtype)
            ])

            # Construct full sequence: prompt + response + EOS
            full_input_ids = torch.cat([prompt_input_ids, response_ids_with_eos])
            full_attention_mask = torch.cat([
                prompt_attention_mask,
                torch.ones_like(response_ids_with_eos)
            ])

            # Use loss_mask instead of ignore_index=-100 (aligned with latest verl)
            # Labels: full sequence (no -100 masking)
            # loss_mask: 0 for prompt tokens, 1 for response tokens to train on
            prompt_length = prompt_input_ids.shape[0]
            response_length = response_ids_with_eos.shape[0]  # Now includes EOS token
            labels = full_input_ids.clone()  # Use full sequence as labels

            # Create loss_mask for SFT training
            loss_mask = full_attention_mask.clone().to(dtype=torch.float32)

            # CRITICAL: Mask out ALL prompt tokens (should NOT train on predicting prompt)
            # This ensures we only train on response token predictions
            if prompt_length > 0:
                loss_mask[:min(prompt_length, loss_mask.size(0))] = 0

            # CRITICAL: DO NOT mask EOS token!
            # The shifting in loss computation automatically handles "no token after EOS"
            # We MUST train on the transition: last_response_token -> EOS
            # With EOS added: [prompt] [response] [EOS]
            # - Prompt tokens: loss_mask=0 (don't train on them)
            # - Response tokens: loss_mask=1 (train on predicting each response token)
            # - EOS token: loss_mask=1 (train on predicting EOS from last response token!)
            # After shift, there's no position after EOS, so it's automatically not trained
            #
            # OLD BUGGY CODE (caused infinite repetition):
            # loss_mask[min(prompt_length + response_length, loss_mask.size(0)) - 1] = 0

            # Truncate if needed (apply to all tensors)
            if full_input_ids.shape[0] > self.max_length:
                logger.warning(
                    f"Sequence length {full_input_ids.shape[0]} exceeds max_length {self.max_length}, truncating"
                )
                full_input_ids = full_input_ids[:self.max_length]
                full_attention_mask = full_attention_mask[:self.max_length]
                labels = labels[:self.max_length]
                loss_mask = loss_mask[:self.max_length]
                prompt_length = min(prompt_length, self.max_length)
                response_length = min(response_length, self.max_length - prompt_length)

            # Build result dictionary with SHARED keys (always generated)
            result = {
                "input_ids": full_input_ids,
                "attention_mask": full_attention_mask,
                "labels": labels,
                "loss_mask": loss_mask,  # Used in both SFT and step-GRPO
            }

            # Add step-GRPO specific keys if requested
            if self.dataset_mode == "step_grpo":
                # Construct response_mask for step-GRPO compatibility
                # Both loss_mask and response_mask include EOS (consistent after bug fix)
                # This matches rollout_service.py's response_mask construction (lines 685-709)
                # response_mask: [0, ..., 0 (prompt), 1, ..., 1 (response + EOS)]
                response_mask = full_attention_mask.clone().to(dtype=torch.float32)

                # Mask out prompt tokens only
                if prompt_length > 0:
                    response_mask[:prompt_length] = 0

                # Construct responses field (mirrors input_ids for consistency)
                responses = full_input_ids.clone()

                # Assign reward: Expert traces are successful by definition (reward = 1.0)
                # This matches rollout cluster's eval_results (1.0 = success, 0.0 = failed)
                rewards = torch.tensor([1.0], dtype=torch.float32)

                # Add step-GRPO fields
                result["response_mask"] = response_mask
                result["responses"] = responses
                result["rewards"] = rewards

            # Add vision inputs based on mode
            if self.save_obs_messages:
                # NEW PATH: Save obs_messages for reconstruction in trainer/actor
                # This reduces storage from ~67GB to ~0.8GB (98.8% reduction)
                result["obs_messages"] = messages
            else:
                # OLD PATH: Save preprocessed pixel_values (backward compatible)
                if "pixel_values" in prompt_result:
                    result["pixel_values"] = prompt_result["pixel_values"]
                if "image_grid_thw" in prompt_result:
                    result["image_grid_thw"] = prompt_result["image_grid_thw"]

            # Compute position_ids using Qwen2-VL's MRoPE (Multi-dimensional Rotary Position Embedding)
            # This is CRITICAL for training - matches env_worker.get_train_dict() logic
            #
            # Why this matters:
            # 1. Qwen2-VL uses 3D position indices: [temporal, height, width]
            # 2. Image tokens get special spatial position encoding (h, w dimensions)
            # 3. Text tokens get standard sequential encoding (t dimension only)
            # 4. Shape: [3, seq_len] instead of standard [seq_len]
            #
            # Must be computed AFTER tokenization because it depends on:
            # - input_ids: to locate image_pad tokens
            # - image_grid_thw: spatial dimensions of each image
            # - attention_mask: to handle padding correctly
            position_ids = get_rope_index(
                self.processor,
                input_ids=full_input_ids,
                image_grid_thw=result.get("image_grid_thw"),
                attention_mask=full_attention_mask,
            )
            result["position_ids"] = position_ids

            return result

        except Exception as e:
            logger.error(f"Tokenization failed: {e}")
            return None


class DatasetWriter:
    """
    Write tokenized samples to disk.

    NOTE: This class is kept for reference but not used in parallel processing.
    In parallel mode, each worker saves samples directly to avoid synchronization overhead.
    """

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.total_samples = 0

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_sample(self, sample: Dict, domain: str, task_id: str, step_idx: int):
        """
        Save a single tokenized sample to disk.

        Filename format: {task_id}_{step_idx}.pt
        File structure: domain/task_id_{step_idx}.pt

        Args:
            sample: Tokenized sample dictionary
            domain: Domain name (e.g., "os", "chrome")
            task_id: Task identifier
            step_idx: Step index (0-based)
        """
        # Create domain subdirectory
        domain_dir = self.output_dir / domain
        domain_dir.mkdir(exist_ok=True)

        # Save with format: domain/{task_id}_{step_idx}.pt
        filename = f"{task_id}_{step_idx}.pt"
        output_path = domain_dir / filename

        torch.save(sample, output_path)
        self.total_samples += 1

        if self.total_samples % 100 == 0:
            logger.info(f"Saved {self.total_samples} samples")

    def save_metadata(self, metadata: Dict):
        """Save dataset metadata."""
        metadata_path = self.output_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved metadata to {metadata_path}")


# Global worker state (initialized once per worker process)
_worker_tokenizer = None
_worker_builder = None
_worker_loader = None


def init_worker(config_dict):
    """
    Initialize worker process with shared tokenizer and processor.

    This function is called once per worker process when the pool is created.
    It initializes heavy components (tokenizer, processor) that will be reused
    across all traces processed by this worker.

    Args:
        config_dict: Configuration containing model_name_or_path, max_length, dataset_mode, save_obs_messages, plan_injection, etc.
    """
    global _worker_tokenizer, _worker_builder, _worker_loader

    # Initialize components once per worker
    _worker_loader = TraceLoader(config_dict["jsonl_root"], config_dict["screenshot_root"])
    _worker_builder = ConversationBuilder(plan_injection=config_dict.get("plan_injection", False))
    _worker_tokenizer = SFTTokenizer(
        config_dict["model_name_or_path"],
        config_dict["max_length"],
        config_dict.get("dataset_mode", "sft"),
        config_dict.get("save_obs_messages", False)
    )


def process_single_trace(args_tuple):
    """
    Process a single trace in parallel worker.

    Uses global worker state (_worker_tokenizer, _worker_builder, _worker_loader)
    initialized by init_worker() at pool creation time.

    Args:
        args_tuple: Tuple of (domain, task_id, config_dict)
            config_dict must contain "overwrite" key (bool)

    Returns:
        Dict with processing results:
        {
            "domain": str,
            "task_id": str,
            "success": bool,
            "num_steps": int,
            "skipped_steps": int,  # Steps skipped due to existing files (when overwrite=False)
            "failed_steps": List[Tuple],
            "error": Optional[str]
        }
    """
    global _worker_tokenizer, _worker_builder, _worker_loader

    domain, task_id, config = args_tuple

    result = {
        "domain": domain,
        "task_id": task_id,
        "success": False,
        "num_steps": 0,
        "skipped_steps": 0,
        "failed_steps": [],
        "error": None
    }

    try:
        # Load trace steps using shared loader
        steps = _worker_loader.load_trace(domain, task_id)
        if not steps:
            result["error"] = "Failed to load trace"
            return result

        # Limit steps if specified
        if config.get("max_steps_per_trace"):
            steps = steps[:config["max_steps_per_trace"]]

        # Pre-check: If overwrite is False, check if ALL output files exist
        # This avoids expensive processing if trace is already complete
        if not config.get("overwrite", False):
            output_dir = Path(config["output_dir"])
            domain_dir = output_dir / domain

            all_files_exist = True
            for step_idx in range(len(steps)):
                filename = f"{task_id}_{step_idx}.pt"
                output_path = domain_dir / filename
                if not output_path.exists():
                    all_files_exist = False
                    break

            # If all files exist, skip this entire trace
            if all_files_exist:
                result["skipped_steps"] = len(steps)
                result["success"] = True
                return result

        # CRITICAL: Pre-load all images once to avoid O(N²) reloading
        _worker_builder.preload_images(steps)

        # Process each step
        for step_idx in range(len(steps)):
            try:
                # Check if output file already exists
                output_dir = Path(config["output_dir"])
                domain_dir = output_dir / domain
                filename = f"{task_id}_{step_idx}.pt"
                output_path = domain_dir / filename

                # Skip if file exists and overwrite is False
                if output_path.exists() and not config.get("overwrite", False):
                    result["skipped_steps"] += 1
                    continue

                # Build conversation input using shared builder
                step_input = _worker_builder.build_step_input(steps, step_idx)

                # Tokenize using shared tokenizer
                tokenized = _worker_tokenizer.tokenize_sample(
                    step_input["messages"],
                    step_input["ground_truth"]
                )

                if tokenized is None:
                    result["failed_steps"].append((domain, task_id, step_idx, "Tokenization failed"))
                    continue

                # Add metadata
                tokenized["metadata"] = step_input["metadata"]

                # Save sample to disk
                domain_dir.mkdir(parents=True, exist_ok=True)
                torch.save(tokenized, output_path)

                result["num_steps"] += 1

            except Exception as e:
                result["failed_steps"].append((domain, task_id, step_idx, str(e)))
                continue

        result["success"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Build SFT dataset from converted traces"
    )
    parser.add_argument(
        "--jsonl_root",
        type=str,
        default="./data/converted_traces",
        help="Root directory containing JSONL trace files"
    )
    parser.add_argument(
        "--screenshot_root",
        type=str,
        default="./data/raw_traces",
        help="Root directory containing screenshot images"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for SFT dataset"
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Path to model for tokenizer/processor (e.g., Qwen/Qwen2-VL-7B-Instruct)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=65536,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--max_traces",
        type=int,
        default=None,
        help="Limit number of traces (for testing)"
    )
    parser.add_argument(
        "--max_steps_per_trace",
        type=int,
        default=None,
        help="Limit number of steps per trace (for testing)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of parallel workers for processing traces"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, reprocess all traces. If not set, skip steps that already have output files."
    )
    parser.add_argument(
        "--dataset_mode",
        type=str,
        choices=["sft", "step_grpo"],
        default="sft",
        help="Dataset generation mode: 'sft' for SFT baseline (only loss_mask), 'step_grpo' for trace replacement (adds response_mask, responses, rewards)"
    )
    parser.add_argument(
        "--save_obs_messages",
        action="store_true",
        help="Save obs_messages (conversation history with base64 images) instead of pixel_values for reconstruction mode. Reduces storage by 98%%."
    )
    parser.add_argument(
        "--plan_injection",
        action="store_true",
        help="Plan injection mode: Remove injected plan from step 0's instruction. The instruction contains the task followed by a numbered plan that needs to be removed."
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Discover traces (only need TraceLoader for discovery)
    logger.info("Discovering traces...")
    loader = TraceLoader(args.jsonl_root, args.screenshot_root)
    traces = loader.discover_all_traces()

    if args.max_traces:
        traces = traces[:args.max_traces]
        logger.info(f"Limited to {args.max_traces} traces for testing")

    logger.info(f"Found {len(traces)} traces to process")
    logger.info(f"Using {args.num_workers} parallel workers")
    logger.info(f"Dataset mode: {args.dataset_mode}")
    logger.info(f"Save obs_messages (reconstruction mode): {args.save_obs_messages}")
    logger.info(f"Plan injection mode: {args.plan_injection}")
    logger.info(f"Overwrite mode: {'enabled' if args.overwrite else 'disabled (skipping existing files)'}")

    # Prepare config for workers
    worker_config = {
        "jsonl_root": args.jsonl_root,
        "screenshot_root": args.screenshot_root,
        "output_dir": args.output_dir,
        "model_name_or_path": args.model_name_or_path,
        "max_length": args.max_length,
        "max_steps_per_trace": args.max_steps_per_trace,
        "overwrite": args.overwrite,
        "dataset_mode": args.dataset_mode,
        "save_obs_messages": args.save_obs_messages,
        "plan_injection": args.plan_injection,
    }

    # Statistics
    total_steps = 0
    total_skipped = 0
    failed_traces = []
    failed_steps = []

    # Process traces in parallel
    # Use initializer to create tokenizer once per worker (not per trace)
    logger.info("Processing traces in parallel...")
    logger.info(f"Initializing {args.num_workers} workers (each will load tokenizer once)...")
    with ProcessPoolExecutor(
        max_workers=args.num_workers,
        initializer=init_worker,
        initargs=(worker_config,)
    ) as executor:
        # Submit all tasks
        future_to_trace = {
            executor.submit(process_single_trace, (domain, task_id, worker_config)): (domain, task_id)
            for domain, task_id in traces
        }

        # Process results as they complete
        with tqdm(total=len(traces), desc="Processing traces") as pbar:
            for future in as_completed(future_to_trace):
                result = future.result()

                if result["success"]:
                    total_steps += result["num_steps"]
                    total_skipped += result.get("skipped_steps", 0)
                    failed_steps.extend(result["failed_steps"])
                else:
                    failed_traces.append((result["domain"], result["task_id"], result["error"]))

                pbar.update(1)

    # Save metadata
    # Build fields_generated based on save_obs_messages flag
    if args.save_obs_messages:
        vision_fields = ["obs_messages"]  # Reconstruction mode
    else:
        vision_fields = ["pixel_values", "image_grid_thw"]  # Direct mode

    metadata = {
        "total_traces": len(traces),
        "total_steps": total_steps,
        "total_skipped": total_skipped,
        "failed_traces": [
            {"domain": d, "task_id": t, "reason": r}
            for d, t, r in failed_traces
        ],
        "failed_steps": [
            {"domain": d, "task_id": t, "step_idx": s, "reason": r}
            for d, t, s, r in failed_steps
        ],
        "model_name_or_path": args.model_name_or_path,
        "max_length": args.max_length,
        "jsonl_root": args.jsonl_root,
        "screenshot_root": args.screenshot_root,
        "num_workers": args.num_workers,
        "overwrite": args.overwrite,
        "dataset_mode": args.dataset_mode,
        "save_obs_messages": args.save_obs_messages,
        "plan_injection": args.plan_injection,
        "fields_generated": {
            "shared": ["input_ids", "attention_mask", "labels", "loss_mask", "position_ids"] + vision_fields,
            "step_grpo": ["response_mask", "responses", "rewards"] if args.dataset_mode == "step_grpo" else []
        }
    }

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("Dataset Creation Complete!")
    logger.info("="*60)
    logger.info(f"Total traces processed: {len(traces)}")
    logger.info(f"Total steps created: {total_steps}")
    logger.info(f"Total steps skipped: {total_skipped}")
    logger.info(f"Failed traces: {len(failed_traces)}")
    logger.info(f"Failed steps: {len(failed_steps)}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
