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
SFT Dataset utilities for trace-level sampling and loading.
"""

import logging
from pathlib import Path
from typing import List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed

import torch
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - SFTDataset - %(message)s")


class SFTTraceDataset(Dataset):
    """
    Dataset that samples expert TRACES (not individual steps).
    Each item is a (domain, task_id) tuple representing one complete trace.

    This enables trace-level batching where expert_batch_size controls the number
    of traces per batch, not steps.
    """

    def __init__(self, expert_dataset_path: str):
        """
        Initialize SFT trace dataset.

        Args:
            expert_dataset_path: Path to expert dataset directory with structure:
                domain/{task_id}_{step_idx}.pt
        """
        self.expert_dataset_path = Path(expert_dataset_path)
        self.trace_keys = []  # List of (domain, task_id) tuples

        if not self.expert_dataset_path.exists():
            raise ValueError(f"Expert dataset path does not exist: {expert_dataset_path}")

        # Build list of available traces
        for domain_dir in self.expert_dataset_path.iterdir():
            if not domain_dir.is_dir():
                continue
            domain = domain_dir.name

            # Extract unique task_ids from filenames
            task_ids = set()
            for file in domain_dir.glob("*.pt"):
                # Parse: {task_id}_{step_idx}.pt
                task_id = "_".join(file.stem.split("_")[:-1])
                task_ids.add(task_id)

            # Add to trace list
            for task_id in sorted(task_ids):
                self.trace_keys.append((domain, task_id))

        logging.info(f"SFTTraceDataset: Found {len(self.trace_keys)} expert traces in {expert_dataset_path}")

        if len(self.trace_keys) == 0:
            logging.warning(f"No expert traces found in {expert_dataset_path}. Check directory structure.")

    def __len__(self):
        return len(self.trace_keys)

    def __getitem__(self, idx):
        """Return (domain, task_id) for trace sampling"""
        return self.trace_keys[idx]


def collate_sft_traces(trace_keys: List[Tuple[str, str]],
                       expert_dataset_path: str) -> List[Dict]:
    """
    Collate function that loads ALL steps from sampled traces.

    Args:
        trace_keys: List of (domain, task_id) tuples (batch_size traces)
        expert_dataset_path: Path to expert dataset

    Returns:
        List of step dictionaries (flattened across all traces)
    """
    all_steps = []
    dataset_path = Path(expert_dataset_path)

    for domain, task_id in trace_keys:
        domain_dir = dataset_path / domain

        if not domain_dir.exists():
            logging.warning(f"Domain directory not found: {domain_dir}")
            continue

        # Load all steps for this trace (sorted by step index)
        step_files = sorted(domain_dir.glob(f"{task_id}_*.pt"),
                           key=lambda x: int(x.stem.split("_")[-1]))

        if not step_files:
            logging.warning(f"No step files found for trace ({domain}, {task_id})")
            continue

        for step_file in step_files:
            try:
                step_data = torch.load(step_file)
                all_steps.append(step_data)
            except Exception as e:
                logging.error(f"Failed to load step file {step_file}: {e}")
                continue

    logging.debug(f"Loaded {len(all_steps)} total steps from {len(trace_keys)} traces")
    return all_steps


def _load_single_trace(domain: str, task_id: str, dataset_path: Path) -> List[Dict]:
    """
    Load all steps for a single trace.

    Args:
        domain: Domain name
        task_id: Task ID
        dataset_path: Path to expert dataset root

    Returns:
        List of step dictionaries for this trace (sorted by step index)
    """
    domain_dir = dataset_path / domain

    if not domain_dir.exists():
        logging.warning(f"Domain directory not found: {domain_dir}")
        return []

    # Find all step files for this trace
    step_files = sorted(
        domain_dir.glob(f"{task_id}_*.pt"),
        key=lambda x: int(x.stem.split("_")[-1])
    )

    if not step_files:
        logging.warning(f"No step files found for trace ({domain}, {task_id})")
        return []

    # Load all steps sequentially for this trace
    steps = []
    for step_file in step_files:
        try:
            step_data = torch.load(step_file)
            steps.append(step_data)
        except Exception as e:
            logging.error(f"Failed to load step file {step_file}: {e}")
            continue

    return steps


def collate_sft_traces_parallel(trace_keys: List[Tuple[str, str]],
                                 expert_dataset_path: str,
                                 max_workers: int = 8) -> List[Dict]:
    """
    Parallel version of collate_sft_traces that loads multiple traces concurrently.

    Uses ThreadPoolExecutor to parallelize trace loading while maintaining compatibility
    with num_workers=0 in DataLoader (avoids multiprocessing hangs between epochs).

    Args:
        trace_keys: List of (domain, task_id) tuples (batch_size traces)
        expert_dataset_path: Path to expert dataset
        max_workers: Number of threads for parallel loading (default: 8)

    Returns:
        List of step dictionaries (flattened across all traces)
    """
    dataset_path = Path(expert_dataset_path)
    all_steps = []

    # Use ThreadPoolExecutor for parallel trace loading
    # ThreadPoolExecutor is preferred over ProcessPoolExecutor because:
    # 1. torch.load() releases GIL during I/O operations
    # 2. Avoids multiprocessing hangs that occur with num_workers > 0 in DataLoader
    # 3. Lower overhead for task spawning
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all trace loading tasks
        future_to_trace = {
            executor.submit(_load_single_trace, domain, task_id, dataset_path): (domain, task_id)
            for domain, task_id in trace_keys
        }

        # Collect results as they complete
        for future in as_completed(future_to_trace):
            domain, task_id = future_to_trace[future]
            try:
                trace_steps = future.result()
                all_steps.extend(trace_steps)
            except Exception as e:
                logging.error(f"Failed to load trace ({domain}, {task_id}): {e}")
                continue

    logging.debug(f"Loaded {len(all_steps)} total steps from {len(trace_keys)} traces (parallel mode, {max_workers} workers)")
    return all_steps


class SFTLatexOCRDataset(Dataset):
    """
    Dataset for LaTeX OCR samples (flat structure, not trace-based).
    Each item is a single sample (one image -> one LaTeX formula).

    Dataset structure:
        dataset_path/sample_0.pt
        dataset_path/sample_1.pt
        ...
    """

    def __init__(self, dataset_path: str):
        """
        Initialize LaTeX OCR dataset.

        Args:
            dataset_path: Path to dataset directory containing sample_*.pt files
        """
        self.dataset_path = Path(dataset_path)
        self.sample_files = []

        if not self.dataset_path.exists():
            raise ValueError(f"Dataset path does not exist: {dataset_path}")

        # Find all sample files
        self.sample_files = sorted(
            self.dataset_path.glob("sample_*.pt"),
            key=lambda x: int(x.stem.split("_")[1])
        )

        logging.info(f"SFTLatexOCRDataset: Found {len(self.sample_files)} samples in {dataset_path}")

        if len(self.sample_files) == 0:
            logging.warning(f"No sample files found in {dataset_path}. Check directory structure.")

    def __len__(self):
        return len(self.sample_files)

    def __getitem__(self, idx):
        """Load and return a single sample"""
        try:
            sample = torch.load(self.sample_files[idx])
            return sample
        except Exception as e:
            logging.error(f"Failed to load sample {self.sample_files[idx]}: {e}")
            raise


def collate_latex_ocr_samples(samples: List[Dict]) -> List[Dict]:
    """
    Collate function for LaTeX OCR samples.

    Args:
        samples: List of sample dictionaries from dataset

    Returns:
        List of samples (no modification needed, already loaded)
    """
    # Samples are already loaded by __getitem__, just return them
    return samples
