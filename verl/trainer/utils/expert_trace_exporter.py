"""
Expert Trace JSONL Exporter

Exports expert traces from ExpertHashMap to JSONL format matching the reference
structure from traj.jsonl files. Saves traces to separate directories for newly
added vs updated traces.
"""

import base64
import json
import logging
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image

from verl.trainer.expert_hashmap import ExpertStep

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExpertTraceExporter:
    """
    Utility class for exporting expert traces to JSONL format.

    Converts ExpertStep objects (with obs_messages) to traj.jsonl format
    matching the reference structure. Saves images as PNG files and routes
    traces to new_traces/ or updated_traces/ directories.
    """

    def __init__(self, base_output_dir: str = "./expert_traces", tokenizer=None):
        """
        Initialize the ExpertTraceExporter.

        Args:
            base_output_dir: Base directory for all exported traces
            tokenizer: Tokenizer for decoding response tokens to text
        """
        self.base_output_dir = Path(base_output_dir)
        self.new_traces_dir = self.base_output_dir / "new_traces"
        self.updated_traces_dir = self.base_output_dir / "updated_traces"
        self.repetitive_traces_dir = self.base_output_dir / "repetitive_traces"
        self.tokenizer = tokenizer

        # Create directories if they don't exist
        for d in [self.new_traces_dir, self.updated_traces_dir, self.repetitive_traces_dir]:
            d.mkdir(parents=True, exist_ok=True)

        logger.info(f"ExpertTraceExporter initialized with output dir: {self.base_output_dir}")

    def export_trace(self,
                     task_id: str,
                     steps: List[ExpertStep],
                     global_step: int,
                     trace_type: str = "new") -> bool:
        """
        Export a complete trace to JSONL format.

        Args:
            task_id: Unique task identifier
            steps: List of ExpertStep objects representing the trace
            global_step: Current global training step
            trace_type: One of "new", "updated", "repetitive"

        Returns:
            True if export succeeded, False otherwise
        """
        try:
            # 1. Determine output directory based on trace_type
            if trace_type == "new":
                base_dir = self.new_traces_dir
            elif trace_type == "updated":
                base_dir = self.updated_traces_dir
            elif trace_type == "repetitive":
                base_dir = self.repetitive_traces_dir
            else:
                raise ValueError(f"Invalid trace_type: {trace_type}")

            trace_dir = base_dir / f"step_{global_step}_{task_id}"
            trace_dir.mkdir(parents=True, exist_ok=True)

            logger.debug(f"Exporting trace for task {task_id} (step {global_step}, type={trace_type}) to {trace_dir}")

            # 2. Convert each step to JSONL entry
            jsonl_entries = []
            for step_num, step in enumerate(steps):
                entry = self._extract_step_data(step, step_num, trace_dir)
                jsonl_entries.append(entry)

            # 3. Write to temp file (atomic write pattern)
            temp_file = trace_dir / "traj.jsonl.tmp"
            with open(temp_file, "w") as f:
                for entry in jsonl_entries:
                    f.write(json.dumps(entry) + "\n")

            # 4. Atomic rename
            final_file = trace_dir / "traj.jsonl"
            temp_file.rename(final_file)

            logger.debug(f"Successfully exported {len(jsonl_entries)} steps for task {task_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to export trace for task {task_id}: {e}", exc_info=True)
            return False

    def _decode_response(self, step: ExpertStep) -> str:
        """
        Decode response tokens to text.

        Uses response_mask to extract only response tokens (not prompt).

        Args:
            step: ExpertStep containing responses and response_mask

        Returns:
            Decoded prediction text
        """
        if step.responses is None:
            return ""

        try:
            response_tensor = step.responses

            # Use response_mask to extract only response tokens if available
            if step.response_mask is not None and isinstance(step.response_mask, torch.Tensor):
                response_token_ids = response_tensor[step.response_mask.bool()]
            else:
                response_token_ids = response_tensor

            # Decode using tokenizer
            if self.tokenizer is not None:
                return self.tokenizer.decode(response_token_ids.tolist(), skip_special_tokens=True)
            else:
                # Fallback: return truncated string representation
                return str(response_token_ids.tolist())[:500]

        except Exception as e:
            logger.warning(f"Failed to decode response: {e}")
            return ""

    def _extract_step_data(self,
                          step: ExpertStep,
                          step_num: int,
                          output_dir: Path) -> Dict:
        """
        Extract traj.jsonl entry from a single ExpertStep.

        Args:
            step: ExpertStep object containing obs_messages and responses
            step_num: Step number in the trace
            output_dir: Directory where images should be saved

        Returns:
            Dictionary matching traj.jsonl format
        """
        # Initialize with defaults
        instruction = ""
        prediction = ""

        # Extract data from obs_messages
        # obs_messages structure contains INPUT for this step:
        # [
        #   {"role": "system", "content": [{"type": "text", "text": "..."}]},
        #   {"role": "user", "content": [{"type": "text", "text": "instruction"}, {"type": "image", "image": "data:..."}]},
        #   ... history messages ...
        #   {"role": "user", "content": [{"type": "image", "image": "data:..."}]}  <- current screenshot
        # ]

        # Extract instruction from first user message (only for step 0)
        if step_num == 0:
            for msg in step.obs_messages:
                if msg.get("role") == "user":
                    for content in msg.get("content", []):
                        if isinstance(content, dict) and content.get("type") == "text":
                            instruction = content.get("text", "")
                            break
                    if instruction:
                        break

        # Decode prediction from responses (OUTPUT of this step)
        prediction = self._decode_response(step)

        # Save images and get filenames
        screenshot_files = self._save_images(step.obs_messages, step_num, output_dir)
        screenshot_file = screenshot_files[0] if screenshot_files else ""

        # Build traj.jsonl entry matching reference format
        entry = {
            "step_num": step_num,
            "instruction": instruction,  # Only populated for step 0
            "prediction": prediction,
            "action_timestamp": datetime.now().strftime("%Y%m%d@%H%M%S"),
            "action": prediction,  # Store prediction as action (no pyautogui code available)
            "reward": 0,  # Not available in ExpertStep
            "done": False,  # Not available in ExpertStep
            "info": {},
            "screenshot_file": screenshot_file
        }

        return entry

    def _save_images(self,
                     obs_messages: List[Dict],
                     step_num: int,
                     output_dir: Path) -> List[str]:
        """
        Extract base64 images from obs_messages and save as PNG files.

        Args:
            obs_messages: List of message dictionaries
            step_num: Current step number (for filename)
            output_dir: Directory to save images

        Returns:
            List of saved filenames
        """
        saved_files = []
        image_idx = 0

        for msg in obs_messages:
            for content in msg.get("content", []):
                if not isinstance(content, dict):
                    continue

                if content.get("type") == "image":
                    try:
                        # Extract base64 data
                        image_data = content.get("image", "")

                        if image_data.startswith("data:image"):
                            # Format: "data:image/jpeg;base64,<base64_string>"
                            base64_str = image_data.split(",", 1)[1]

                            # Decode to PIL Image
                            img_bytes = base64.b64decode(base64_str)
                            img = Image.open(BytesIO(img_bytes))

                            # Convert to RGB if needed
                            if img.mode != "RGB":
                                img = img.convert("RGB")

                            # Save as PNG
                            filename = f"step_{step_num}_{image_idx}.png"
                            img.save(output_dir / filename, "PNG")
                            saved_files.append(filename)
                            image_idx += 1

                    except Exception as e:
                        logger.warning(f"Failed to save image at step {step_num}, index {image_idx}: {e}")
                        # Continue with other images

        return saved_files
