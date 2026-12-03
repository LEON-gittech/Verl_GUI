#!/usr/bin/env python3
"""
Test different ThreadPool worker counts for tokenization.

Usage:
    python tests/test_threadpool_workers.py --num-samples 64 --model-path ByteDance-Seed/UI-TARS-1.5-7B
"""

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from verl.utils.tokenizer import get_tokenizer, get_processor
from verl.utils.osworld import OSWorldDataset, collate_fn_dataproto

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_sample_messages(num_samples: int, num_images_per_sample: int = 3) -> List[List[Dict]]:
    """Create sample multimodal messages."""
    messages_list = []
    for i in range(num_samples):
        messages = [{"role": "system", "content": "You are a helpful assistant."}]
        for j in range(num_images_per_sample):
            img = Image.fromarray(np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8), mode='RGB')
            messages.append({
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": f"Step {j+1}"}]
            })
            if j < num_images_per_sample - 1:
                messages.append({"role": "assistant", "content": f"Response {j+1}"})
        messages_list.append(messages)
    return messages_list


def test_worker_count(messages_list, tokenizer, processor, num_workers: int) -> float:
    """Test tokenization with specific worker count."""
    dataset = OSWorldDataset(
        messages_list,
        tokenizer=tokenizer,
        processor=processor,
        max_prompt_length=65536,
        truncation="right",
        fast_rollout=False,
        enable_dynamic_padding=True,
    )

    def get_item(idx):
        return dataset[idx]

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(get_item, range(len(dataset))))
    elapsed = time.perf_counter() - start

    # Collate
    collate_start = time.perf_counter()
    _ = collate_fn_dataproto(results, enable_dynamic_padding=True, pad_token_id=tokenizer.pad_token_id)
    collate_time = time.perf_counter() - collate_start

    return elapsed, collate_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="ByteDance-Seed/UI-TARS-1.5-7B")
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--num-images", type=int, default=5)
    args = parser.parse_args()

    logger.info(f"Model: {args.model_path}")
    logger.info(f"Samples: {args.num_samples}, Images/sample: {args.num_images}")
    logger.info(f"CPU count: {os.cpu_count()}")

    # Load tokenizer/processor
    tokenizer = get_tokenizer(args.model_path, trust_remote_code=True)
    processor = get_processor(args.model_path, trust_remote_code=True)

    # Create messages
    logger.info("Creating sample messages...")
    messages_list = create_sample_messages(args.num_samples, args.num_images)

    # Test different worker counts
    worker_counts = [1, 4, 8, 16, 32, 64, 96]
    results = []

    logger.info("=" * 60)
    logger.info("Testing different ThreadPool worker counts...")
    logger.info("=" * 60)

    for num_workers in worker_counts:
        if num_workers > args.num_samples:
            continue

        tok_time, collate_time = test_worker_count(messages_list, tokenizer, processor, num_workers)
        total = tok_time + collate_time
        results.append((num_workers, tok_time, collate_time, total))
        logger.info(f"Workers={num_workers:3d}: tok={tok_time:.2f}s, collate={collate_time:.2f}s, total={total:.2f}s")

    # Summary
    logger.info("=" * 60)
    logger.info("Summary (sorted by total time):")
    logger.info("=" * 60)
    results.sort(key=lambda x: x[3])
    best = results[0]
    for num_workers, tok_time, collate_time, total in results:
        speedup = results[-1][3] / total if results[-1][3] > 0 else 1.0
        marker = "✓ BEST" if num_workers == best[0] else ""
        logger.info(f"Workers={num_workers:3d}: {total:.2f}s ({speedup:.2f}x vs 1 worker) {marker}")

    logger.info(f"\nOptimal worker count: {best[0]} ({best[3]:.2f}s)")


if __name__ == "__main__":
    main()
