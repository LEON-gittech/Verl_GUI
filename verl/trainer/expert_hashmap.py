"""
Expert and SFT HashMap classes for trace management.

This module provides data structures for different training modes:

1. ExpertStep + ExpertHashMap: Trace replacement (reconstruction mode with obs_messages)
2. SFTStep + SFTHashMap: SFT loss computation (direct mode with pixel_values)
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [HashMap] - %(levelname)s - %(message)s")


# =============================================================================
# Expert Step Dataclass (for trace replacement)
# =============================================================================

@dataclass
class ExpertStep:
    """
    Single step for trace replacement. Reconstruction mode only.

    Note: task_id is the hashmap key, NOT stored in each step.
    """
    # Core tensors (required)
    input_ids: torch.Tensor         # [L]
    attention_mask: torch.Tensor    # [L]
    labels: torch.Tensor            # [L]
    position_ids: torch.Tensor      # [3, L]

    # Vision (reconstruction mode)
    obs_messages: List[Dict]        # conversation with base64 images

    # Optional fields (have fallbacks in trace replacement)
    response_mask: Optional[torch.Tensor] = None  # fallback: attention_mask
    responses: Optional[torch.Tensor] = None      # fallback: input_ids
    loss_mask: Optional[torch.Tensor] = None      # fallback: attention_mask.float()

    @classmethod
    def from_dict(cls, d: Dict) -> "ExpertStep":
        """Create ExpertStep from dict (e.g., loaded from .pt file)."""
        return cls(
            input_ids=d["input_ids"],
            attention_mask=d["attention_mask"],
            labels=d["labels"],
            position_ids=d["position_ids"],
            obs_messages=d["obs_messages"],
            response_mask=d.get("response_mask"),
            responses=d.get("responses"),
            loss_mask=d.get("loss_mask"),
        )

    def to_dict(self) -> Dict:
        """Convert to dict for trace replacement compatibility."""
        return {k: v for k, v in {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "position_ids": self.position_ids,
            "obs_messages": self.obs_messages,
            "response_mask": self.response_mask,
            "responses": self.responses,
            "loss_mask": self.loss_mask,
        }.items() if v is not None}


# =============================================================================
# SFT Step Dataclass (for SFT loss computation)
# =============================================================================

@dataclass
class SFTStep:
    """
    Single step for SFT loss computation. Direct mode (pre-tokenized pixel values).

    This is used when loading expert traces for SFT training (not trace replacement).
    Uses pre-computed pixel_values instead of obs_messages reconstruction.

    Note: task_id is the hashmap key, NOT stored in each step.
    """
    # Core tensors (required)
    input_ids: torch.Tensor         # [L]
    attention_mask: torch.Tensor    # [L]
    labels: torch.Tensor            # [L]
    position_ids: torch.Tensor      # [3, L]
    loss_mask: torch.Tensor         # [L] - required for SFT loss

    # Vision inputs (direct mode - pre-computed)
    pixel_values: Optional[torch.Tensor] = None      # [C, H, W] or batched
    image_grid_thw: Optional[torch.Tensor] = None    # [num_images, 3]

    @classmethod
    def from_dict(cls, d: Dict) -> "SFTStep":
        """Create SFTStep from dict (e.g., loaded from .pt file in SFT mode)."""
        return cls(
            input_ids=d["input_ids"],
            attention_mask=d["attention_mask"],
            labels=d["labels"],
            position_ids=d["position_ids"],
            loss_mask=d["loss_mask"],
            pixel_values=d.get("pixel_values"),
            image_grid_thw=d.get("image_grid_thw"),
        )

    def to_dict(self) -> Dict:
        """Convert to dict for SFT training compatibility."""
        return {k: v for k, v in {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "position_ids": self.position_ids,
            "loss_mask": self.loss_mask,
            "pixel_values": self.pixel_values,
            "image_grid_thw": self.image_grid_thw,
        }.items() if v is not None}


# =============================================================================
# SFT HashMap (for SFT loss computation)
# =============================================================================

class SFTHashMap:
    """
    In-memory hashmap of expert traces for SFT loss computation.
    Uses direct mode (pre-tokenized pixel_values).

    Structure: task_id -> List[SFTStep]
    """

    def __init__(self, dataset_path: Optional[str] = None):
        """
        Initialize SFT hashmap.

        Args:
            dataset_path: Path to expert dataset directory with structure:
                domain/{task_id}_{step_idx}.pt (SFT mode, no --save_obs_messages)
        """
        self.traces: Dict[str, List[SFTStep]] = {}
        if dataset_path:
            self._load_traces(dataset_path)

    def _load_traces(self, dataset_path: str):
        """Load SFT expert traces from .pt files (direct mode with pixel_values)."""
        dataset_dir = Path(dataset_path)

        if not dataset_dir.exists():
            logging.warning(f"SFT dataset path does not exist: {dataset_path}")
            return

        # Temporary dict for grouping by task_id
        task_steps: Dict[str, Dict[int, Dict]] = {}

        for domain_dir in dataset_dir.iterdir():
            if not domain_dir.is_dir():
                continue

            # Load .pt files
            for sample_file in domain_dir.glob("*.pt"):
                # Parse filename: {task_id}_{step_idx}.pt
                parts = sample_file.stem.split("_")
                step_idx = int(parts[-1])
                task_id = "_".join(parts[:-1])

                # Load sample
                sample = torch.load(sample_file)

                # Group by task_id
                if task_id not in task_steps:
                    task_steps[task_id] = {}
                task_steps[task_id][step_idx] = sample

        # Convert to sorted lists of SFTStep
        for task_id, steps_dict in task_steps.items():
            sorted_steps = [
                SFTStep.from_dict(steps_dict[i])
                for i in sorted(steps_dict.keys())
            ]
            self.traces[task_id] = sorted_steps

        logging.info(f"SFTHashMap: Loaded {len(self.traces)} expert traces from {dataset_path}")

        # Log sample task IDs for debugging
        if self.traces:
            sample_task_ids = list(self.traces.keys())[:10]
            logging.info(f"SFTHashMap: Sample task IDs (first 10): {sample_task_ids}")

    def has_trace(self, task_id: str) -> bool:
        """Check if we have SFT trace for this task."""
        return task_id in self.traces

    def get_steps(self, task_id: str) -> List[SFTStep]:
        """Get SFT steps for a task."""
        return self.traces.get(task_id, [])

    def get_steps_as_dicts(self, task_id: str) -> List[Dict]:
        """Get SFT steps as dicts (for backward compatibility)."""
        steps = self.get_steps(task_id)
        return [step.to_dict() for step in steps]

    def get_length(self, task_id: str) -> Optional[int]:
        """Get the number of steps in SFT trace for a task."""
        if task_id not in self.traces:
            return None
        return len(self.traces[task_id])

    def __len__(self) -> int:
        return len(self.traces)


# =============================================================================
# Expert HashMap (for trace replacement)
# =============================================================================

class ExpertHashMap:
    """
    In-memory hashmap of expert traces for trace replacement.
    Uses reconstruction mode (obs_messages for lazy pixel reconstruction).

    Structure: task_id -> List[ExpertStep]
    """

    def __init__(self, dataset_path: Optional[str] = None):
        """
        Initialize expert hashmap.

        Args:
            dataset_path: Path to expert dataset directory with structure:
                domain/{task_id}_{step_idx}.pt
        """
        self.traces: Dict[str, List[ExpertStep]] = {}
        self._update_stats = {
            "num_updates": 0,
            "task_update_history": {},
        }
        if dataset_path:
            self._load_traces(dataset_path)

    def _load_traces(self, dataset_path: str):
        """Load expert traces from .pt files."""
        dataset_dir = Path(dataset_path)

        if not dataset_dir.exists():
            logging.warning(f"Expert dataset path does not exist: {dataset_path}")
            return

        # Temporary dict for grouping by task_id
        task_steps: Dict[str, Dict[int, Dict]] = {}

        for domain_dir in dataset_dir.iterdir():
            if not domain_dir.is_dir():
                continue

            # Load .pt files (expert traces)
            for sample_file in domain_dir.glob("*.pt"):
                # Parse filename: {task_id}_{step_idx}.pt
                parts = sample_file.stem.split("_")
                step_idx = int(parts[-1])
                task_id = "_".join(parts[:-1])

                # Load sample
                sample = torch.load(sample_file)

                # Group by task_id
                if task_id not in task_steps:
                    task_steps[task_id] = {}
                task_steps[task_id][step_idx] = sample

        # Convert to sorted lists of ExpertStep
        for task_id, steps_dict in task_steps.items():
            sorted_steps = [
                ExpertStep.from_dict(steps_dict[i])
                for i in sorted(steps_dict.keys())
            ]
            self.traces[task_id] = sorted_steps

        logging.info(f"ExpertHashMap: Loaded {len(self.traces)} expert traces from {dataset_path}")

        # Log sample task IDs for debugging
        if self.traces:
            sample_task_ids = list(self.traces.keys())[:10]
            logging.info(f"ExpertHashMap: Sample task IDs (first 10): {sample_task_ids}")

    def has_trace(self, task_id: str) -> bool:
        """Check if we have expert trace for this task."""
        return task_id in self.traces

    # Alias for backward compatibility
    def has_expert_trace(self, task_id: str) -> bool:
        """Alias for has_trace (backward compatibility)."""
        return self.has_trace(task_id)

    def get_steps(self, task_id: str) -> List[ExpertStep]:
        """Get expert steps for a task."""
        return self.traces.get(task_id, [])

    # Alias for backward compatibility
    def get_expert_steps(self, task_id: str) -> List[Dict]:
        """Get expert steps as dicts (backward compatibility)."""
        steps = self.get_steps(task_id)
        return [step.to_dict() for step in steps]

    def get_length(self, task_id: str) -> Optional[int]:
        """Get the number of steps in expert trace for a task."""
        if task_id not in self.traces:
            return None
        return len(self.traces[task_id])

    # Alias for backward compatibility
    def get_trace_length(self, task_id: str) -> Optional[int]:
        """Alias for get_length (backward compatibility)."""
        return self.get_length(task_id)

    def update_trace(self, task_id: str, steps: List[ExpertStep]) -> bool:
        """
        Update expert trace for a task.

        Args:
            task_id: Task identifier
            steps: List of ExpertStep objects

        Returns:
            True if update was performed
        """
        old_length = self.get_length(task_id)
        new_length = len(steps)

        # Update the trace
        self.traces[task_id] = steps

        # Record statistics
        self._update_stats["num_updates"] += 1
        if task_id not in self._update_stats["task_update_history"]:
            self._update_stats["task_update_history"][task_id] = []
        self._update_stats["task_update_history"][task_id].append((
            self._update_stats["num_updates"],
            old_length if old_length is not None else 0,
            new_length
        ))

        logging.debug(
            f"[ExpertHashMap] Updated task {task_id}: "
            f"{old_length if old_length is not None else 'NEW'} → {new_length} steps"
        )
        return True

    def get_update_stats(self) -> Dict[str, Any]:
        """Get statistics about hash map updates."""
        return {
            "total_updates": self._update_stats["num_updates"],
            "num_tasks_updated": len(self._update_stats["task_update_history"]),
            "task_update_history": self._update_stats["task_update_history"],
        }

    def get_state_size_info(self) -> Dict[str, Any]:
        """Get information about state size for logging."""
        total_steps = sum(len(steps) for steps in self.traces.values())
        return {
            "num_traces": len(self.traces),
            "total_steps": total_steps,
            "num_updates": self._update_stats.get("num_updates", 0),
        }

    def save_state(self, path: str) -> bool:
        """
        Persist hashmap state to disk atomically.

        Args:
            path: Absolute path to save state (e.g., ./dynamic_hashmap_cache/exp1/hashmap_state.pt)

        Returns:
            True if save succeeded, False otherwise
        """
        try:
            # Prepare serializable state
            state = {
                "traces": {},
                "update_stats": self._update_stats,
                "version": 1,  # For future compatibility
            }

            # Convert ExpertStep objects to dicts for serialization
            for task_id, steps in self.traces.items():
                state["traces"][task_id] = [step.to_dict() for step in steps]

            # Atomic save: write to temp file, then rename
            path_obj = Path(path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            temp_path = path_obj.with_suffix(".pt.tmp")

            torch.save(state, temp_path)
            temp_path.rename(path_obj)

            logging.debug(f"[ExpertHashMap] Saved state: {len(self.traces)} traces to {path}")
            return True

        except Exception as e:
            logging.error(f"[ExpertHashMap] Failed to save state: {e}")
            return False

    def load_state(self, path: str) -> bool:
        """
        Load hashmap state from disk, replacing current state.

        Args:
            path: Absolute path to load state from

        Returns:
            True if load succeeded, False otherwise
        """
        try:
            path_obj = Path(path)
            if not path_obj.exists():
                logging.warning(f"[ExpertHashMap] State file not found: {path}")
                return False

            state = torch.load(path_obj, weights_only=False)

            # Validate version for future compatibility
            version = state.get("version", 1)
            if version > 1:
                logging.warning(f"[ExpertHashMap] Unknown state version {version}, may have compatibility issues")

            # Restore traces (convert dicts back to ExpertStep)
            self.traces = {}
            for task_id, steps_dicts in state.get("traces", {}).items():
                self.traces[task_id] = [ExpertStep.from_dict(d) for d in steps_dicts]

            # Restore update stats
            self._update_stats = state.get("update_stats", {
                "num_updates": 0,
                "task_update_history": {},
            })

            logging.debug(f"[ExpertHashMap] Loaded state: {len(self.traces)} traces from {path}")
            return True

        except Exception as e:
            logging.error(f"[ExpertHashMap] Failed to load state: {e}")
            return False

    def __len__(self) -> int:
        return len(self.traces)
