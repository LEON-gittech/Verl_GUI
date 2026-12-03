#!/usr/bin/env python3
"""
Convert Agent S2 / framework expert GUI traces into UI-TARS JSONL format.

This script implements the trace conversion pipeline described in the BEPA paper
(Appendix: Prompt Template for S2 -> UI-TARS Trace Conversion). It transforms
raw execution traces (containing executor_plan, reflection, and pyautogui_action)
into UI-TARS-style `Thought: ...\nAction: ...` JSONL files compatible with
`scripts/build_dataset_from_traces.py`.

Supported input layouts:
  1. `{input_dir}/{domain}/{task_id}/traj.jsonl` (standard OSWorld / Agent S2 output)
  2. `{input_dir}/{domain}/{task_id}.jsonl`

Output layout:
  `{output_dir}/{domain}/{task_id}.jsonl`

Environment variables:
  OPENAI_API_KEY   API key for the OpenAI-compatible LLM endpoint (required)
  OPENAI_BASE_URL  Optional custom base URL for OpenAI-compatible endpoints

Example usage:
  python scripts/convert_expert_traces.py \\
    --input_dir ./data/raw_traces \\
    --output_dir ./data/converted_traces \\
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


TRACE_CONVERSION_SYSTEM_PROMPT = """You are an expert at converting S2 GUI automation traces into UI-TARS format.

Your Task: Transform S2's executor_plan, reflection, and pyautogui_action into UI-TARS format with both natural language Thought and action notation.

Input (S2 Format):
- executor_plan: screenshot analysis and next-action planning.
- reflection: reflection on current progress (may be null).
- pyautogui_action: the executed PyAutoGUI code (e.g., pyautogui.click(1265, 245, clicks=1, button='left')).

Output (UI-TARS Format):
Thought: {natural language reasoning in 1-3 sentences}
Action: {UI-TARS action notation}

UI-TARS Action Space: you must output actions using the following templates:
click(start_box='<|box_start|>(x1,y1)<|box_end|>')
left_double(start_box='<|box_start|>(x1,y1)<|box_end|>')
right_single(start_box='<|box_start|>(x1,y1)<|box_end|>')
drag(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x3,y3)<|box_end|>')
hotkey(key='key1 key2 ...')
type(content='xxx')  # Use \\', \\", and \\n with escaping.
scroll(start_box='<|box_start|>(x1,y1)<|box_end|>', direction='down or up or right or left')
wait()  # Sleep for 5s and take a screenshot
finished(content='xxx')

Critical Requirements:
1. Box tokens: you must include <|box_start|> and <|box_end|> around coordinates in start_box and end_box.
2. Coordinate format: <|box_start|>(x,y)<|box_end|> where x,y are numbers.
3. Hotkey: space-separated keys (e.g., 'ctrl c', 'ctrl shift b', or a single key like 'pagedown').
4. Scroll: start_box is optional---include it only if the PyAutoGUI action specifies coordinates.
5. Escaping: use \\' for single quotes, \\" for double quotes, and \\n for newlines.

Thought Guidelines:
1. Use first-person perspective ("I see...", "I notice...", "Let me...").
2. Be natural and conversational, not robotic.
3. Keep it concise.
4. Focus on what you observe and what you plan to do next.

Example:
Given executor_plan, reflection, and pyautogui_action, output:
Thought: I see the Chrome window open on the Puzzle Game 2048 page. To access more options, I should open the browser menu.
Action: click(start_box='<|box_start|>(1265,245)<|box_end|>')"""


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


def extract_s2_fields(step: Dict) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract (executor_plan, reflection, pyautogui_action) from a trace step dict."""
    info = step.get("info") if isinstance(step.get("info"), dict) else {}
    response = step.get("response")

    executor_plan = step.get("executor_plan") or info.get("executor_plan")
    reflection = step.get("reflection") if "reflection" in step else info.get("reflection")
    pyautogui_action = (
        step.get("pyautogui_action")
        or info.get("pyautogui_action")
        or step.get("action")
    )

    if isinstance(response, dict):
        executor_plan = executor_plan or response.get("executor_plan") or response.get("plan")
        if reflection is None:
            reflection = response.get("reflection")
        pyautogui_action = pyautogui_action or response.get("pyautogui_action")
    elif isinstance(response, str) and not executor_plan:
        executor_plan = response

    return executor_plan, reflection, pyautogui_action


def normalize_uitars_prediction(raw_output: str) -> str:
    """Normalize LLM response into clean `Thought: ...\\nAction: ...` format."""
    text = raw_output.strip()
    # Strip optional markdown code fences
    text = re.sub(r"^```(?:[a-zA-Z]+)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text).strip()

    thought_match = re.search(r"Thought:\s*(.+?)(?=\n\s*Action:|\Z)", text, re.DOTALL)
    action_match = re.search(r"Action:\s*(.+)", text, re.DOTALL)

    if thought_match and action_match:
        thought = " ".join(thought_match.group(1).strip().splitlines())
        action = action_match.group(1).strip().splitlines()[0].strip()
        return f"Thought: {thought}\nAction: {action}"
    return text


def convert_step(
    client: OpenAI,
    model: str,
    instruction: str,
    executor_plan: Optional[str],
    reflection: Optional[str],
    pyautogui_action: Optional[str],
    max_retries: int = 3,
) -> str:
    """Call OpenAI API to convert a single S2 step into UI-TARS Thought/Action format."""
    user_payload = json.dumps(
        {
            "task_instruction": instruction,
            "executor_plan": executor_plan,
            "reflection": reflection,
            "pyautogui_action": pyautogui_action,
        },
        ensure_ascii=False,
        indent=2,
    )

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": TRACE_CONVERSION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.0,
            )
            content = resp.choices[0].message.content or ""
            return normalize_uitars_prediction(content)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to convert step after {max_retries} attempts: {last_err}")


def process_trace(
    domain: str,
    task_id: str,
    trace_path: Path,
    output_dir: Path,
    client: OpenAI,
    model: str,
    overwrite: bool,
) -> Tuple[str, str, str, int]:
    """Convert one trace file and write `{output_dir}/{domain}/{task_id}.jsonl`."""
    out_file = output_dir / domain / f"{task_id}.jsonl"
    if out_file.exists() and not overwrite:
        return domain, task_id, "skipped", 0

    raw_steps: List[Dict] = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_steps.append(json.loads(line))

    if not raw_steps:
        return domain, task_id, "empty", 0

    instruction = ""
    for step in raw_steps:
        if step.get("instruction"):
            instruction = step["instruction"]
            break

    # OSWorld traj.jsonl often logs step 0 as action="reset" for the initial screenshot.
    action_steps = [
        s for s in raw_steps if str(s.get("action", "")).strip().lower() != "reset"
    ]
    if not action_steps:
        return domain, task_id, "empty", 0

    converted_steps: List[Dict] = []
    for idx, step in enumerate(action_steps):
        executor_plan, reflection, pyautogui_action = extract_s2_fields(step)
        prediction = convert_step(
            client=client,
            model=model,
            instruction=instruction,
            executor_plan=executor_plan,
            reflection=reflection,
            pyautogui_action=pyautogui_action,
        )
        converted_steps.append(
            {
                "step_num": idx,
                "instruction": instruction if idx == 0 else step.get("instruction", instruction),
                "prediction": prediction,
                "action": pyautogui_action or "",
                "screenshot_file": step.get("screenshot_file", ""),
            }
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(".jsonl.tmp")
    with open(tmp_file, "w", encoding="utf-8") as f:
        for entry in converted_steps:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    tmp_file.replace(out_file)

    return domain, task_id, "converted", len(converted_steps)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch convert S2 expert traces to UI-TARS Thought/Action JSONL format."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Root directory of raw expert traces ({input_dir}/{domain}/{task_id}[/traj].jsonl).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for converted JSONL traces ({output_dir}/{domain}/{task_id}.jsonl).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model name for trace conversion (default: gpt-4o).",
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
        help="Overwrite existing converted trace files.",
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

    counts = {"converted": 0, "skipped": 0, "empty": 0, "failed": 0}
    total_steps = 0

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

        with tqdm(total=len(futures), desc="Converting traces") as pbar:
            for future in as_completed(futures):
                domain, task_id = futures[future]
                try:
                    _, _, status, n_steps = future.result()
                    counts[status] = counts.get(status, 0) + 1
                    total_steps += n_steps
                except Exception as exc:
                    counts["failed"] += 1
                    logger.error(f"Failed converting {domain}/{task_id}: {exc}")
                pbar.update(1)

    logger.info(
        f"Done. converted={counts['converted']} ({total_steps} steps), "
        f"skipped={counts['skipped']}, empty={counts['empty']}, failed={counts['failed']}"
    )
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
