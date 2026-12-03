#!/usr/bin/env python3
"""
Delete Azure merged checkpoints with retention policy.

Retention Policy: Keep only checkpoints where (step-1) % 4 == 0
Examples:
  - KEEP: step 1, 5, 9, 13, 17, 21, 25...
  - DELETE: step 2, 3, 4, 6, 7, 8, 10, 11, 12...

Usage:
    # Set SAS token via environment variable (recommended)
    export AZURE_SAS_TOKEN="?<your_sas_token>"

    # Preview deletions (dry-run mode) - uses default storage account and container
    python scripts/cleanup_azure_checkpoints.py \
        --root-path "1080p_history1_step_grpo_uitars1.5_trace_replacement" \
        --dry-run

    # Actually delete checkpoints (using defaults)
    python scripts/cleanup_azure_checkpoints.py \
        --root-path "1080p_history1_step_grpo_uitars1.5_trace_replacement"

    # With custom storage account and container
    python scripts/cleanup_azure_checkpoints.py \
        --storage-account myaccount \
        --container mycontainer \
        --root-path "checkpoint" \
        --dry-run

    # Automated deletion (skip confirmation)
    python scripts/cleanup_azure_checkpoints.py \
        --root-path "checkpoint" \
        --auto-confirm

    # Or use --sas-token argument directly
    python scripts/cleanup_azure_checkpoints.py \
        --sas-token "?sv=..." \
        --root-path "checkpoint"

Required SAS token permissions: list, read, delete
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

# Ensure we import azcopy_wrapper from the local project, not from site-packages
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from azcopy_wrapper.azcopy_client import AzClient
from azcopy_wrapper.azcopy_utilities import (
    AzRemoteSASLocation,
    AzListOptions,
    AzRemoveOptions
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def parse_checkpoint_step(path: str) -> int | None:
    """
    Extract step number from merged checkpoint path.

    Args:
        path: File path containing checkpoint name

    Returns:
        Step number or None if not a valid checkpoint path

    Examples:
        >>> parse_checkpoint_step("checkpoint/global_step_100_merged/config.json")
        100
        >>> parse_checkpoint_step("checkpoint/global_step_5_merged")
        5
    """
    match = re.search(r'global_step_(\d+)_merged', path)
    return int(match.group(1)) if match else None


def should_keep_checkpoint(step: int) -> bool:
    """
    Check if checkpoint should be kept based on retention policy.

    Retention policy: Keep only checkpoints where (step-1) % 4 == 0

    Args:
        step: Checkpoint step number

    Returns:
        True if checkpoint should be kept, False if should be deleted

    Examples:
        >>> should_keep_checkpoint(1)   # (1-1) % 4 = 0
        True
        >>> should_keep_checkpoint(2)   # (2-1) % 4 = 1
        False
        >>> should_keep_checkpoint(5)   # (5-1) % 4 = 0
        True
        >>> should_keep_checkpoint(9)   # (9-1) % 4 = 0
        True
    """
    return (step - 1) % 8 == 0


def list_merged_checkpoints(
    client: AzClient,
    storage_account: str,
    container: str,
    sas_token: str,
    root_path: str
) -> List[Tuple[int, str]]:
    """
    List all merged checkpoints in Azure storage.

    Args:
        client: AzClient instance
        storage_account: Azure storage account name
        container: Azure container name
        sas_token: SAS token with list permissions
        root_path: Root checkpoint directory path

    Returns:
        List of (step_number, checkpoint_name) tuples, sorted by step
    """
    remote_location = AzRemoteSASLocation(
        storage_account=storage_account,
        container=container,
        path=root_path,
        sas_token=sas_token
    )

    list_options = AzListOptions(
        output_type="json",
        machine_readable=True
    )

    logging.info(f"Listing checkpoints in {storage_account}/{container}/{root_path}...")

    try:
        result = client.list(
            location=remote_location,
            list_options=list_options
        )

        if not result.completed:
            logging.error(f"Failed to list checkpoints: {result.error_msg}")
            return []

        # Parse checkpoint steps from file paths
        checkpoint_steps = {}  # step -> checkpoint_name

        for item in result.items:
            path = item.get('Path', '')
            if '_merged' in path:
                step = parse_checkpoint_step(path)
                if step is not None:
                    # Extract checkpoint directory name (e.g., "global_step_100_merged")
                    checkpoint_name = f"global_step_{step}_merged"
                    checkpoint_steps[step] = checkpoint_name

        # Convert to sorted list
        checkpoints = [(step, name) for step, name in checkpoint_steps.items()]
        checkpoints.sort()

        logging.info(f"Found {len(checkpoints)} unique merged checkpoint steps")

        return checkpoints

    except Exception as e:
        logging.error(f"Error listing checkpoints: {e}")
        return []


def delete_checkpoint(
    client: AzClient,
    storage_account: str,
    container: str,
    sas_token: str,
    checkpoint_path: str
) -> bool:
    """
    Delete a checkpoint directory from Azure storage.

    Args:
        client: AzClient instance
        storage_account: Azure storage account name
        container: Azure container name
        sas_token: SAS token with delete permissions
        checkpoint_path: Full path to checkpoint directory

    Returns:
        True if deletion successful, False otherwise
    """
    remote_location = AzRemoteSASLocation(
        storage_account=storage_account,
        container=container,
        path=checkpoint_path,
        sas_token=sas_token
    )

    remove_options = AzRemoveOptions(
        recursive=True
    )

    try:
        result = client.remove(
            location=remote_location,
            remove_options=remove_options
        )
        return result.completed
    except Exception as e:
        logging.error(f"Failed to delete {checkpoint_path}: {e}")
        return False


def print_summary(checkpoints: List[Tuple[int, str]], to_keep: List[Tuple[int, str]], to_delete: List[Tuple[int, str]]):
    """Print detailed summary of checkpoint deletion plan."""
    print("\n" + "=" * 80)
    print("CHECKPOINT DELETION SUMMARY")
    print("=" * 80)
    print(f"\nRetention Policy: Keep checkpoints where (step-1) % 4 == 0")
    print(f"\nTotal checkpoints: {len(checkpoints)}")
    print(f"To keep: {len(to_keep)}")
    print(f"To delete: {len(to_delete)}")

    if to_keep:
        keep_steps = sorted([s for s, _ in to_keep])
        # Show first 20 and last 5 if list is long
        if len(keep_steps) > 25:
            keep_display = keep_steps[:20] + ['...'] + keep_steps[-5:]
        else:
            keep_display = keep_steps
        print(f"\nCheckpoints to KEEP (steps): {keep_display}")

    if to_delete:
        delete_steps = sorted([s for s, _ in to_delete])
        # Show first 20 and last 5 if list is long
        if len(delete_steps) > 25:
            delete_display = delete_steps[:20] + ['...'] + delete_steps[-5:]
        else:
            delete_display = delete_steps
        print(f"\nCheckpoints to DELETE (steps): {delete_display}")

        print("\nDetailed deletion list (first 20):")
        for i, (step, name) in enumerate(sorted(to_delete)[:20], 1):
            print(f"  {i:3}. Step {step:4}: {name}")
        if len(to_delete) > 20:
            print(f"  ... and {len(to_delete) - 20} more")

    print("=" * 80 + "\n")


def print_results(deleted_count: int, failed_count: int, kept_count: int):
    """Print final deletion results."""
    print("\n" + "=" * 80)
    print("DELETION COMPLETE")
    print("=" * 80)
    print(f"Successfully deleted: {deleted_count}")
    print(f"Failed deletions: {failed_count}")
    print(f"Retained checkpoints: {kept_count}")

    # Estimate storage saved (assuming 7GB per checkpoint)
    estimated_gb_per_checkpoint = 7.0
    saved_gb = deleted_count * estimated_gb_per_checkpoint
    print(f"\nEstimated storage saved: ~{saved_gb:.1f} GB (assuming {estimated_gb_per_checkpoint}GB per checkpoint)")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Delete Azure merged checkpoints with retention policy: keep only (step-1) % 4 == 0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Set SAS token via environment variable (recommended)
  export AZURE_SAS_TOKEN="?<your_sas_token>"

  # Preview deletions (using default storage account and container)
  %(prog)s --root-path "checkpoint" --dry-run

  # Preview deletions (with custom storage account and container)
  %(prog)s --storage-account myaccount --container mycontainer \\
           --root-path "checkpoint" --dry-run

  # Actually delete (using defaults)
  %(prog)s --root-path "checkpoint"

  # Automated deletion
  %(prog)s --root-path "checkpoint" --auto-confirm

  # Or specify SAS token directly
  %(prog)s --sas-token "?sv=..." --root-path "checkpoint"
        """
    )

    parser.add_argument(
        '--storage-account',
        required=False,
        default=os.environ.get('AZURE_STORAGE_ACCOUNT'),
        help='Azure storage account name (or set AZURE_STORAGE_ACCOUNT env var)'
    )
    parser.add_argument(
        '--container',
        required=False,
        default=os.environ.get('AZURE_CONTAINER'),
        help='Azure container name (or set AZURE_CONTAINER env var)'
    )
    parser.add_argument(
        '--sas-token',
        required=False,
        default=None,
        help='SAS token with list, read, and delete permissions (can also set via AZURE_SAS_TOKEN env var)'
    )
    parser.add_argument(
        '--root-path',
        required=True,
        help='Root checkpoint directory path (e.g., "checkpoint" or "experiment/checkpoint")'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Preview deletions without actually deleting'
    )
    parser.add_argument(
        '--auto-confirm',
        action='store_true',
        help='Skip confirmation prompt (use with caution!)'
    )

    args = parser.parse_args()

    if not args.storage_account:
        parser.error("Storage account must be provided via --storage-account or AZURE_STORAGE_ACCOUNT environment variable")
    if not args.container:
        parser.error("Container must be provided via --container or AZURE_CONTAINER environment variable")

    # Get SAS token from command line or environment variable
    sas_token = args.sas_token
    if not sas_token:
        sas_token = os.environ.get('AZURE_SAS_TOKEN')
        if not sas_token:
            parser.error("SAS token must be provided via --sas-token argument or AZURE_SAS_TOKEN environment variable")
        logging.info("Using SAS token from AZURE_SAS_TOKEN environment variable")
    else:
        logging.info("Using SAS token from command-line argument")

    # Initialize Azure client
    logging.info("Initializing Azure client...")
    client = AzClient()

    # List all merged checkpoints
    checkpoints = list_merged_checkpoints(
        client,
        args.storage_account,
        args.container,
        sas_token,
        args.root_path
    )

    if not checkpoints:
        logging.info("No merged checkpoints found")
        return 0

    # Categorize checkpoints based on retention policy
    to_keep = []
    to_delete = []

    for step, name in checkpoints:
        if should_keep_checkpoint(step):
            to_keep.append((step, name))
        else:
            to_delete.append((step, name))

    # Display summary
    print_summary(checkpoints, to_keep, to_delete)

    if not to_delete:
        logging.info("No checkpoints need to be deleted")
        return 0

    # Dry run mode
    if args.dry_run:
        logging.info("DRY RUN MODE - No deletions will be performed")
        logging.info(f"Would delete {len(to_delete)} checkpoints")
        return 0

    # Confirmation
    if not args.auto_confirm:
        print(f"⚠️  WARNING: This will permanently delete {len(to_delete)} checkpoints from Azure storage!")
        print(f"Storage account: {args.storage_account}")
        print(f"Container: {args.container}")
        print(f"Root path: {args.root_path}")
        response = input(f"\nAre you sure you want to delete {len(to_delete)} checkpoints? [yes/no]: ")
        if response.lower() not in ['yes', 'y']:
            logging.info("Deletion cancelled by user")
            return 0

    # Perform deletions
    logging.info(f"Starting deletion of {len(to_delete)} checkpoints...")

    deleted_count = 0
    failed_count = 0

    for i, (step, name) in enumerate(to_delete, 1):
        checkpoint_path = f"{args.root_path}/{name}"

        logging.info(f"[{i}/{len(to_delete)}] Deleting step {step}: {checkpoint_path}")

        if delete_checkpoint(client, args.storage_account, args.container, sas_token, checkpoint_path):
            deleted_count += 1
            logging.info(f"✓ Deleted step {step}")
        else:
            failed_count += 1
            logging.error(f"✗ Failed to delete step {step}")

    # Final summary
    print_results(deleted_count, failed_count, len(to_keep))

    # Return non-zero exit code if any deletions failed
    return 1 if failed_count > 0 else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
