#!/usr/bin/env python3
"""
Extract concise step-by-step plans from expert GUI traces for BEPA LEVEL-1 self-rolling.

This script implements the plan summary pipeline described in the BEPA paper
(Appendix: Prompt Template for Plan Summary). It analyzes complete execution traces
(removing exploratory steps, mistakes, and redundancies) and saves clean plans
in `{output_dir}/{domain}/{task_id}.txt` format compatible with:
  - `OSWorld/mm_agents/injection_handler.py` (`PromptInjectionHandler`)
  - `verl/task_manager/services/plan_injection_service.py` (`PlanInjectionService`)

Expected output file format:
  Task: <brief task description>

  1. <step one>
  2. <step two>
  ...

Supported input layouts:
  1. `{input_dir}/{domain}/{task_id}/traj.jsonl`
  2. `{input_dir}/{domain}/{task_id}.jsonl`

Environment variables:
  OPENAI_API_KEY   API key for the OpenAI-compatible LLM endpoint (required)
  OPENAI_BASE_URL  Optional custom base URL for OpenAI-compatible endpoints

Example usage:
  python scripts/extract_expert_plans.py \\
    --input_dir ./data/raw_traces \\
    --output_dir ./OSWorld/plan \\
    --model gpt-4o \\
    --workers 8
"""

import argparse
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


PLAN_SUMMARY_PROMPT = """You are an expert at converting technical GUI automation traces into clear, actionable step-by-step plans.

Your Task:
Analyze the complete execution trace and generate a clean, effective step-by-step plan.
The trace contains all actions that were performed, including exploratory actions, mistakes, and corrections.
Your job is to extract only the effective actions that contributed to task completion.

Critical Requirements:
1. Filter out exploratory / trial-and-error steps: remove actions that
   - were exploratory attempts that did not work,
   - were mistakes that needed correction,
   - were redundant or duplicated,
   - were verification steps that did not contribute to progress.
2. Keep only effective steps: include actions that
   - successfully moved the task forward,
   - were necessary for completion,
   - represent the optimal path to achieve the goal.
3. Consolidate related actions: if multiple execution steps accomplish one logical action, combine them into a single step.

Output Format:
Generate a clean, numbered step-by-step plan that:
1. starts with a brief task description,
2. lists each action as a simple, clear step,
3. uses action verbs (click, type, select, drag, press, etc.),
4. removes technical details and purposes,
5. combines related sub-steps when logical,
6. maintains the essential flow of actions,
7. contains only effective actions (no trial-and-error or exploration).

Example:
Task: Create a desktop shortcut for the current website

1. Press Ctrl+L to focus the address bar
2. Type "mathsisfun.com/games/2048.html" and press Enter
3. Click the three-dot Chrome menu button (top-right)
4. Click "Cast, save and share"
5. Click "Create shortcut..."
6. Click the "Create" button in the dialog

Now convert the following trace into a step-by-step plan:"""


def discover_traces(input_dir: Path) -> List[Tuple[str, str, Path]]:
    """Discover trace JSONL files under `{input_dir}/{domain}/`."""
    traces: List[Tuple[str, str, Path]] = []
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    for domain_dir in sorted(input_dir.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name
        for entry in sorted(domain_dir.iterdir()):
            if entry.is_file() and entry.suffix == ".jsonl":
                traces.append((domain, entry.stem, entry))
            elif entry.is_dir():
                traj_file = entry / "traj.jsonl"
                if traj_file.exists():
                    traces.append((domain, entry.name, traj_file))
    return traces


def format_trace_for_summary(steps: List[Dict]) -> Tuple[str, str]:
    """Build a readable trace transcript and extract task instruction."""
    instruction = ""
    for step in steps:
        if step.get("instruction"):
            instruction = step["instruction"]
            break

    lines: List[str] = []
    if instruction:
        lines.append(f"Task Instruction: {instruction}\n")

    step_idx = 0
    for step in steps:
        action = step.get("action")
        if isinstance(action, str) and action.strip().lower() == "reset":
            continue

        info = step.get("info") if isinstance(step.get("info"), dict) else {}
        prediction = step.get("prediction")
        executor_plan = step.get("executor_plan") or info.get("executor_plan")
        reflection = step.get("reflection") if "reflection" in step else info.get("reflection")
        pyautogui_action = step.get("pyautogui_action") or info.get("pyautogui_action") or action

        parts = [f"Step {step_idx + 1}:"]
        if prediction:
            parts.append(f"  {prediction}")
        else:
            if executor_plan:
                parts.append(f"  executor_plan: {executor_plan}")
            if reflection:
                parts.append(f"  reflection: {reflection}")
            if pyautogui_action:
                parts.append(f"  pyautogui_action: {pyautogui_action}")

        lines.append("\n".join(parts))
        step_idx += 1

    return instruction, "\n".join(lines)


def normalize_plan_output(raw_output: str, fallback_instruction: str) -> str:
    """
    Normalize extracted plan to match `PromptInjectionHandler._load_plan_for_task`.

    `PromptInjectionHandler` expects line 0 to start with `Task:`, line 1 to be
    blank, and lines 2+ to contain the numbered steps.
    """
    text = raw_output.strip()
    text = re.sub(r"^```(?:[a-zA-Z]+)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text).strip()

    lines = [line.rstrip() for line in text.splitlines()]
    # Drop leading empty lines
    while lines and not lines[0].strip():
        lines.pop(0)

    if lines and lines[0].startswith("Task:"):
        task_line = lines[0].strip()
        rest = [ln.strip() for ln in lines[1:] if ln.strip()]
    else:
        task_desc = fallback_instruction.splitlines()[0].strip() if fallback_instruction else "Complete the GUI task"
        task_line = f"Task: {task_desc}"
        rest = [ln.strip() for ln in lines if ln.strip()]

    return f"{task_line}\n\n" + "\n".join(rest) + "\n"


def extract_plan(
    client: OpenAI,
    model: str,
    trace_text: str,
    fallback_instruction: str,
    max_retries: int = 3,
) -> str:
    """Call OpenAI API to summarize an execution trace into a clean plan."""
    user_message = f"{PLAN_SUMMARY_PROMPT}\n\n{trace_text}"

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.0,
            )
            content = resp.choices[0].message.content or ""
            return normalize_plan_output(content, fallback_instruction)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to extract plan after {max_retries} attempts: {last_err}")


def process_trace(
    domain: str,
    task_id: str,
    trace_path: Path,
    output_dir: Path,
    client: OpenAI,
    model: str,
    overwrite: bool,
) -> Tuple[str, str, str]:
    """Extract plan for one trace and write `{output_dir}/{domain}/{task_id}.txt`."""
    out_file = output_dir / domain / f"{task_id}.txt"
    if out_file.exists() and not overwrite:
        return domain, task_id, "skipped"

    steps: List[Dict] = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                steps.append(json.loads(line))

    if not steps:
        return domain, task_id, "empty"

    instruction, trace_text = format_trace_for_summary(steps)
    plan_text = extract_plan(
        client=client,
        model=model,
        trace_text=trace_text,
        fallback_instruction=instruction,
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".txt.tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(plan_text)
    tmp_file.replace(out_file)

    return domain, task_id, "extracted"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract concise step-by-step plans from expert GUI traces."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Root directory of expert traces ({input_dir}/{domain}/{task_id}[/traj].jsonl).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for plan files ({output_dir}/{domain}/{task_id}.txt).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model name for plan summarization (default: gpt-4o).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent worker threads (default: 8).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing plan files.",
    )
    parser.add_argument(
        "--max_traces",
        type=int,
        default=None,
        help="Optional limit on number of traces to process.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY environment variable is not set.")
        return 1

    base_url = os.environ.get("OPENAI_BASE_URL")
    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    traces = discover_traces(input_dir)
    if args.max_traces is not None:
        traces = traces[: args.max_traces]

    logger.info(f"Discovered {len(traces)} traces in {input_dir}")
    if not traces:
        return 0

    counts = {"extracted": 0, "skipped": 0, "empty": 0, "failed": 0}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_trace,
                domain,
                task_id,
                trace_path,
                output_dir,
                client,
                args.model,
                args.overwrite,
            ): (domain, task_id)
            for domain, task_id, trace_path in traces
        }

        with tqdm(total=len(futures), desc="Extracting plans") as pbar:
            for future in as_completed(futures):
                domain, task_id = futures[future]
                try:
                    _, _, status = future.result()
                    counts[status] = counts.get(status, 0) + 1
                except Exception as exc:
                    counts["failed"] += 1
                    logger.error(f"Failed extracting plan for {domain}/{task_id}: {exc}")
                pbar.update(1)

    logger.info(
        f"Done. extracted={counts['extracted']}, skipped={counts['skipped']}, "
        f"empty={counts['empty']}, failed={counts['failed']}"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
