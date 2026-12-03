#!/usr/bin/env python3
"""
Group trace files by task_id.

Input files follow the pattern: step_{step_number}_{task_id}
Output: Creates directories named by task_id containing all steps for that task.
"""

import os
import re
import shutil
import argparse
from pathlib import Path
from collections import defaultdict


def parse_trace_filename(filename: str) -> tuple[int | None, str | None]:
    """
    Parse trace filename to extract step number and task_id.

    Pattern: step_{step_number}_{task_id}
    Example: step_10_10a730d5-d414-4b40-b479-684bed1ae522

    Returns:
        (step_number, task_id) or (None, None) if pattern doesn't match
    """
    # Match: step_{number}_{uuid}
    pattern = r'^step_(\d+)_([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})$'
    match = re.match(pattern, filename, re.IGNORECASE)

    if match:
        step_number = int(match.group(1))
        task_id = match.group(2)
        return step_number, task_id

    return None, None


def group_traces_by_taskid(source_dir: str, output_dir: str, copy: bool = True, verbose: bool = True):
    """
    Group trace files by task_id.

    Args:
        source_dir: Source directory containing trace files
        output_dir: Output directory for grouped traces
        copy: If True, copy files; if False, create symlinks
        verbose: Print progress information
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)

    if not source_path.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    # Group files by task_id
    task_groups = defaultdict(list)
    unmatched = []

    for item in source_path.iterdir():
        step_num, task_id = parse_trace_filename(item.name)

        if task_id:
            task_groups[task_id].append((step_num, item))
        else:
            unmatched.append(item.name)

    if verbose:
        print(f"Source: {source_dir}")
        print(f"Output: {output_dir}")
        print(f"Found {len(task_groups)} unique task_ids")
        print(f"Total files to process: {sum(len(v) for v in task_groups.values())}")
        if unmatched:
            print(f"Unmatched files (skipped): {len(unmatched)}")

    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)

    # Process each task group
    for task_id, files in task_groups.items():
        task_dir = output_path / task_id
        task_dir.mkdir(exist_ok=True)

        # Sort by step number
        files.sort(key=lambda x: x[0])

        for step_num, src_file in files:
            dst_file = task_dir / src_file.name

            if src_file.is_dir():
                if copy:
                    if dst_file.exists():
                        shutil.rmtree(dst_file)
                    shutil.copytree(src_file, dst_file)
                else:
                    if not dst_file.exists():
                        dst_file.symlink_to(src_file.absolute())
            else:
                if copy:
                    shutil.copy2(src_file, dst_file)
                else:
                    if not dst_file.exists():
                        dst_file.symlink_to(src_file.absolute())

        if verbose:
            print(f"  {task_id}: {len(files)} steps (step {files[0][0]} to {files[-1][0]})")

    if verbose:
        print(f"\nDone! Output written to: {output_dir}")

    return task_groups


def main():
    parser = argparse.ArgumentParser(
        description="Group trace files by task_id",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Copy files to grouped output
  python group_traces_by_taskid.py /path/to/traces /path/to/output

  # Create symlinks instead of copying
  python group_traces_by_taskid.py /path/to/traces /path/to/output --symlink

  # Quiet mode
  python group_traces_by_taskid.py /path/to/traces /path/to/output -q
"""
    )

    parser.add_argument("source_dir", help="Source directory containing trace files")
    parser.add_argument("output_dir", help="Output directory for grouped traces")
    parser.add_argument("--symlink", "-s", action="store_true",
                        help="Create symlinks instead of copying files")
    parser.add_argument("--quiet", "-q", action="store_true",
                        help="Suppress progress output")

    args = parser.parse_args()

    group_traces_by_taskid(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        copy=not args.symlink,
        verbose=not args.quiet
    )


if __name__ == "__main__":
    main()
