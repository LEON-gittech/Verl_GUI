#!/usr/bin/env python3
"""
Simplified CLI for Azure blob storage operations.

Usage:
    cpcli cp <src> <dest>       Auto-detect upload/download
    cpcli ls [path]             List files in Azure
    cpcli rm <path>             Remove files from Azure
    cpcli token <container>     Set/update SAS token for a container

Examples:
    # Full Azure URL
    cpcli cp https://myaccount.blob.core.windows.net/mycontainer/checkpoint/step_100 ./local

    # Short form (container/path, requires AZURE_STORAGE_ACCOUNT env var)
    cpcli cp mycontainer/checkpoint/step_100 ./local

    # Upload
    cpcli cp ./local mycontainer/checkpoint/new_step

    # List
    cpcli ls mycontainer/checkpoint/

    # Set token for a container
    cpcli token mycontainer
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# Add parent directory to path for standalone installation
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

# Configure logging to show progress
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    stream=sys.stdout
)

from azcopy_wrapper.azcopy_client import AzClient
from azcopy_wrapper.azcopy_utilities import (
    AzRemoteSASLocation,
    AzLocalLocation,
    AzCopyOptions,
    AzListOptions,
    AzRemoveOptions,
)
from azcopy_wrapper.sas_token_validation import is_sas_token_session_expired

# Default configuration
DEFAULT_STORAGE_ACCOUNT = os.environ.get("AZURE_STORAGE_ACCOUNT", "")
TOKEN_CACHE_DIR = Path.home() / ".cpcli"
TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / "tokens.json"
# Project-level tokens file (in project root)
PROJECT_TOKENS_FILE = Path(_parent_dir) / "tokens.json"


class TokenCache:
    """Manage SAS tokens per container."""

    def __init__(self):
        self.cache_file = TOKEN_CACHE_FILE
        self.project_tokens_file = PROJECT_TOKENS_FILE
        self._ensure_cache_dir()
        self.tokens = self._load_cache()
        self.project_tokens = self._load_project_tokens()

    def _ensure_cache_dir(self):
        """Create cache directory if it doesn't exist."""
        TOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _load_cache(self) -> dict:
        """Load tokens from user cache file."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _load_project_tokens(self) -> dict:
        """Load tokens from project-level tokens.json."""
        if self.project_tokens_file.exists():
            try:
                with open(self.project_tokens_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    def _save_cache(self):
        """Save tokens to user cache file."""
        with open(self.cache_file, "w") as f:
            json.dump(self.tokens, f, indent=2)

    def get_token(self, container: str) -> str | None:
        """
        Get SAS token for a container.

        Priority:
        1. User cache (~/.cpcli/tokens.json)
        2. Project tokens (<project_root>/tokens.json)

        Returns None if not found or expired.
        """
        # First check user cache
        token = self.tokens.get(container)
        if token:
            if is_sas_token_session_expired(token):
                print(f"SAS token for '{container}' in user cache has expired.", file=sys.stderr)
            else:
                return token

        # Then check project tokens
        token = self.project_tokens.get(container)
        if token:
            if is_sas_token_session_expired(token):
                print(f"SAS token for '{container}' in project tokens has expired.", file=sys.stderr)
            else:
                # Copy to user cache for faster access next time
                self.tokens[container] = token
                self._save_cache()
                return token

        return None

    def set_token(self, container: str, token: str):
        """Set SAS token for a container in user cache."""
        # Ensure token starts with ?
        if not token.startswith("?"):
            token = "?" + token
        self.tokens[container] = token
        self._save_cache()

    def prompt_for_token(self, container: str) -> str:
        """Prompt user for SAS token."""
        print(f"\nSAS token for container '{container}' is missing or expired.")
        print("Please enter the SAS token (starts with '?sv=' or 'sv='):")
        token = input().strip()
        if not token:
            print("Error: No token provided.", file=sys.stderr)
            sys.exit(1)
        self.set_token(container, token)
        print(f"Token saved for '{container}'.")
        return self.tokens[container]


# Global token cache
_token_cache = None


def get_token_cache() -> TokenCache:
    """Get or create the global token cache."""
    global _token_cache
    if _token_cache is None:
        _token_cache = TokenCache()
    return _token_cache


def parse_azure_path(path: str) -> tuple[str, str, str]:
    """
    Parse Azure path and return (storage_account, container, blob_path).

    Supports formats:
    - https://account.blob.core.windows.net/container/path/to/blob
    - container/path/to/blob
    """
    # Check if it's a full URL
    if path.startswith("https://") or path.startswith("http://"):
        parsed = urlparse(path)
        # Extract storage account from hostname
        # Format: account.blob.core.windows.net
        hostname = parsed.netloc
        match = re.match(r"^([^.]+)\.blob\.core\.windows\.net$", hostname)
        if not match:
            print(f"Error: Invalid Azure blob URL: {path}", file=sys.stderr)
            sys.exit(1)
        storage_account = match.group(1)

        # Extract container and path from URL path
        # Format: /container/path/to/blob
        url_path = parsed.path.lstrip("/")
        if "/" in url_path:
            container, blob_path = url_path.split("/", 1)
        else:
            container = url_path
            blob_path = ""

        return storage_account, container, blob_path

    # Short form: container/path/to/blob
    if not DEFAULT_STORAGE_ACCOUNT:
        print(
            "Error: AZURE_STORAGE_ACCOUNT environment variable must be set when using short form 'container/path'.",
            file=sys.stderr,
        )
        sys.exit(1)
    path = path.lstrip("/")
    if "/" in path:
        container, blob_path = path.split("/", 1)
    else:
        container = path
        blob_path = ""

    return DEFAULT_STORAGE_ACCOUNT, container, blob_path


def get_sas_token_for_container(container: str) -> str:
    """Get SAS token for a container, prompting if needed."""
    cache = get_token_cache()
    token = cache.get_token(container)
    if token is None:
        token = cache.prompt_for_token(container)
    return token


def is_auth_error(error_msg: str) -> bool:
    """Check if the error is an authentication/authorization error."""
    auth_indicators = [
        "AuthenticationFailed",
        "403",
        "Server failed to authenticate",
        "Authorization header is formed correctly",
        "SAS token is expired",
        "authentication failed",
        "authorization failed",
    ]
    error_lower = error_msg.lower()
    return any(indicator.lower() in error_lower for indicator in auth_indicators)


def invalidate_token_for_container(container: str):
    """Remove cached token for a container to force re-prompt."""
    cache = get_token_cache()
    if container in cache.tokens:
        del cache.tokens[container]
        cache._save_cache()
        print(f"Invalidated cached token for '{container}'.", file=sys.stderr)


def make_remote_location(path: str) -> AzRemoteSASLocation:
    """Create AzRemoteSASLocation from path (URL or short form)."""
    storage_account, container, blob_path = parse_azure_path(path)
    sas_token = get_sas_token_for_container(container)

    return AzRemoteSASLocation(
        storage_account=storage_account,
        container=container,
        path=blob_path,
        sas_token=sas_token,
    )


def is_azure_path(path: str) -> bool:
    """Check if path is an Azure path (URL or container/path format)."""
    # Full URL
    if path.startswith("https://") or path.startswith("http://"):
        return True
    # Check if it looks like container/path (doesn't start with . or / and contains /)
    if not path.startswith(".") and not path.startswith("/"):
        # Could be a container name or container/path
        # We'll treat anything that doesn't exist locally as Azure path
        return not os.path.exists(path)
    return False


def is_upload(src: str, dest: str) -> bool:
    """Auto-detect if operation is upload based on source existence."""
    return os.path.exists(src)


def cmd_cp(args):
    """Handle copy command with auto-detection."""
    client = AzClient()
    max_auth_retries = 2  # Allow one retry after re-prompting for token

    for attempt in range(max_auth_retries):
        try:
            if is_upload(args.src, args.dest):
                # Upload: local -> remote
                local = AzLocalLocation(path=args.src)
                remote = make_remote_location(args.dest)
                if attempt == 0:
                    print(f"Uploading: {args.src} -> {args.dest}")
                src, dest = local, remote
                container = remote.container
            else:
                # Download: remote -> local
                remote = make_remote_location(args.src)
                local = AzLocalLocation(path=args.dest)
                if attempt == 0:
                    print(f"Downloading: {args.src} -> {args.dest}")
                src, dest = remote, local
                container = remote.container

            options = AzCopyOptions(
                recursive=args.recursive,
                overwrite_existing=args.overwrite,
            )

            if args.verbose:
                # Mask SAS token for display
                src_str = str(src)
                if "?sv=" in src_str:
                    src_str = src_str.split("?sv=")[0] + "<SAS_TOKEN>"
                dest_str = str(dest)
                if "?sv=" in dest_str:
                    dest_str = dest_str.split("?sv=")[0] + "<SAS_TOKEN>"
                print(f"Source: {src_str}")
                print(f"Dest: {dest_str}")

            result = client.copy(src, dest, options)

            if result.completed:
                print(f"Completed: {result.number_of_transfers_completed} transfers, "
                      f"{result.total_bytes_transferred} bytes")
                if result.number_of_transfers_failed > 0:
                    print(f"Failed: {result.number_of_transfers_failed} transfers", file=sys.stderr)
                    sys.exit(1)
                return  # Success, exit the retry loop
            else:
                raise Exception(result.error_msg)

        except Exception as e:
            error_msg = str(e)

            # Check if this is an auth error and we can retry
            if is_auth_error(error_msg) and attempt < max_auth_retries - 1:
                print(f"\nAuthentication failed. The SAS token may be invalid or expired.", file=sys.stderr)
                print(f"Error: {error_msg[:200]}...", file=sys.stderr)

                # Invalidate the cached token and prompt for new one
                invalidate_token_for_container(container)
                cache = get_token_cache()
                cache.prompt_for_token(container)

                print(f"\nRetrying with new token...\n")
                continue
            else:
                # Not an auth error or out of retries
                print(f"Error: {error_msg}", file=sys.stderr)
                sys.exit(1)


def cmd_ls(args):
    """Handle list command."""
    client = AzClient()
    path = args.path or ""
    max_auth_retries = 2

    if not path:
        print("Error: Please specify a container or path to list.", file=sys.stderr)
        print("Example: cpcli ls mycontainer/checkpoint/", file=sys.stderr)
        sys.exit(1)

    for attempt in range(max_auth_retries):
        try:
            remote = make_remote_location(path)
            container = remote.container

            options = AzListOptions(
                output_type="text",
                machine_readable=True,
            )

            result = client.list(remote, options)

            if result.completed:
                print(result.output_text)
                return  # Success
            else:
                raise Exception(result.error_msg)

        except Exception as e:
            error_msg = str(e)

            if is_auth_error(error_msg) and attempt < max_auth_retries - 1:
                print(f"\nAuthentication failed. The SAS token may be invalid or expired.", file=sys.stderr)
                print(f"Error: {error_msg[:200]}...", file=sys.stderr)

                invalidate_token_for_container(container)
                cache = get_token_cache()
                cache.prompt_for_token(container)

                print(f"\nRetrying with new token...\n")
                continue
            else:
                print(f"Error: {error_msg}", file=sys.stderr)
                sys.exit(1)


def cmd_rm(args):
    """Handle remove command."""
    client = AzClient()
    max_auth_retries = 2

    for attempt in range(max_auth_retries):
        try:
            remote = make_remote_location(args.path)
            container = remote.container

            options = AzRemoveOptions(
                recursive=args.recursive,
                dry_run=args.dry_run,
            )

            if args.dry_run and attempt == 0:
                print(f"Dry run - would remove: {args.path}")

            result = client.remove(remote, options)

            if result.completed:
                print(f"Removed: {result.number_of_files_removed} files, "
                      f"{result.number_of_folders_removed} folders")
                return  # Success
            else:
                raise Exception(result.error_msg)

        except Exception as e:
            error_msg = str(e)

            if is_auth_error(error_msg) and attempt < max_auth_retries - 1:
                print(f"\nAuthentication failed. The SAS token may be invalid or expired.", file=sys.stderr)
                print(f"Error: {error_msg[:200]}...", file=sys.stderr)

                invalidate_token_for_container(container)
                cache = get_token_cache()
                cache.prompt_for_token(container)

                print(f"\nRetrying with new token...\n")
                continue
            else:
                print(f"Error: {error_msg}", file=sys.stderr)
                sys.exit(1)


def cmd_token(args):
    """Handle token management command."""
    cache = get_token_cache()
    container = args.container

    if args.show:
        # Show current token (masked)
        token = cache.tokens.get(container)
        if token:
            # Show first 20 chars + ...
            masked = token[:20] + "..." if len(token) > 20 else token
            expired = is_sas_token_session_expired(token)
            status = " (EXPIRED)" if expired else " (valid)"
            print(f"{container}: {masked}{status}")
        else:
            print(f"No token found for '{container}'")
    elif args.delete:
        # Delete token
        if container in cache.tokens:
            del cache.tokens[container]
            cache._save_cache()
            print(f"Token deleted for '{container}'")
        else:
            print(f"No token found for '{container}'")
    else:
        # Set new token
        cache.prompt_for_token(container)


def cmd_tokens(args):
    """List all cached tokens."""
    cache = get_token_cache()
    if not cache.tokens:
        print("No tokens cached.")
        return

    print("Cached tokens:")
    for container, token in cache.tokens.items():
        masked = token[:20] + "..." if len(token) > 20 else token
        try:
            expired = is_sas_token_session_expired(token)
            status = " (EXPIRED)" if expired else " (valid)"
        except Exception:
            status = " (unknown)"
        print(f"  {container}: {masked}{status}")


def main():
    parser = argparse.ArgumentParser(
        prog="cpcli",
        description="Simplified CLI for Azure blob storage operations",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # cp command
    cp_parser = subparsers.add_parser("cp", help="Copy files (auto-detect upload/download)")
    cp_parser.add_argument("src", help="Source path (Azure URL, container/path, or local path)")
    cp_parser.add_argument("dest", help="Destination path")
    cp_parser.add_argument("-r", "--recursive", action="store_true", default=True,
                          help="Recursive copy (default: True)")
    cp_parser.add_argument("--no-recursive", action="store_false", dest="recursive",
                          help="Disable recursive copy")
    cp_parser.add_argument("--overwrite", action="store_true", default=False,
                          help="Overwrite existing files")
    cp_parser.add_argument("-v", "--verbose", action="store_true", default=False,
                          help="Show verbose output")
    cp_parser.set_defaults(func=cmd_cp)

    # ls command
    ls_parser = subparsers.add_parser("ls", help="List files in Azure")
    ls_parser.add_argument("path", nargs="?", default="",
                          help="Remote path (Azure URL or container/path)")
    ls_parser.set_defaults(func=cmd_ls)

    # rm command
    rm_parser = subparsers.add_parser("rm", help="Remove files from Azure")
    rm_parser.add_argument("path", help="Remote path to remove")
    rm_parser.add_argument("-r", "--recursive", action="store_true", default=True,
                          help="Recursive remove (default: True)")
    rm_parser.add_argument("--no-recursive", action="store_false", dest="recursive",
                          help="Disable recursive remove")
    rm_parser.add_argument("--dry-run", action="store_true", default=False,
                          help="Preview without removing")
    rm_parser.set_defaults(func=cmd_rm)

    # token command
    token_parser = subparsers.add_parser("token", help="Manage SAS token for a container")
    token_parser.add_argument("container", help="Container name")
    token_parser.add_argument("--show", action="store_true", help="Show current token (masked)")
    token_parser.add_argument("--delete", action="store_true", help="Delete cached token")
    token_parser.set_defaults(func=cmd_token)

    # tokens command (list all)
    tokens_parser = subparsers.add_parser("tokens", help="List all cached tokens")
    tokens_parser.set_defaults(func=cmd_tokens)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
