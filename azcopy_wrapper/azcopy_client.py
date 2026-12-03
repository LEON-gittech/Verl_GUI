import re
import os
import warnings
import logging
import subprocess
import time

from typing import Optional, Union
from azcopy_wrapper.azcopy_summary import (
    get_transfer_copy_summary_info,
    get_sync_summary_info,
    get_remove_summary_info,
)
from azcopy_wrapper.azcopy_utilities import (
    AzCopyJobInfo,
    AzCopyOptions,
    AzLocalLocation,
    AzRemoteSASLocation,
    AzSyncJobInfo,
    AzSyncOptions,
    AzListOptions,
    AzListJobInfo,
    AzRemoveOptions,
    AzRemoveJobInfo,
    LocationType,
)
from azcopy_wrapper.sas_token_validation import is_sas_token_session_expired
from azcopy_wrapper.utils.execute_command import execute_command


class AzClient:
    """
    Azcopy client to execute commands for the user
    If azcopy is already installed in the system, then the client will directly use that exe

    For ex. If the azcopy binary file exists in /usr/local/bin/, then client will by default use that file.

    But if the usr wants to use another specific file which is stored in some other location, then they will have to
    specify it while creating the AzClient object
    """

    exe_to_use: str
    artefact_dir: Optional[str]

    def __init__(
        self, exe_to_use: str = "azcopy", artefact_dir: Optional[str] = None
    ) -> None:
        self.exe_to_use = exe_to_use
        self.artefact_dir = artefact_dir

    def copy(
        self,
        src: Union[AzRemoteSASLocation, AzLocalLocation],
        dest: Union[AzRemoteSASLocation, AzLocalLocation],
        transfer_options: AzCopyOptions,
    ) -> AzCopyJobInfo:
        """
        Copies that data from source to destionation
        with the transfer options specified
        """
        import re

        # Generating the command to be used for subprocess
        cmd = [
            self.exe_to_use,
            "copy",
            str(src),
            str(dest),
        ] + transfer_options.get_options_list()

        # Creating AzCopyJobInfo object to store the job info
        job_info = AzCopyJobInfo()

        try:
            summary = ""
            # A boolean flag to be set as True when
            # azcopy starts sending summary information
            unlock_summary = False
            
            # Track progress for clean logging
            last_percent = -1
            operation = "upload" if isinstance(src, AzLocalLocation) else "download"

            for output_line in execute_command(cmd):
                # Suppress verbose output, will handle logging separately

                # Extracting the percent complete information from the
                # current output line and updating it in the job_info
                if "%" in output_line:

                    percent_expression = r"(?P<percent_complete>\d+\.\d+) %,"
                    transfer_match = re.match(percent_expression, output_line)

                    if transfer_match is not None:
                        transfer_info = transfer_match.groupdict()

                        job_info.percent_complete = float(
                            transfer_info["percent_complete"]
                        )
                        
                        # Log progress at 10% intervals
                        current_percent = int(job_info.percent_complete)
                        if current_percent >= last_percent + 10:
                            logging.info(f"Azure {operation} progress: {current_percent}%")
                            last_percent = current_percent

                # If azcopy has started sending summary then
                # appending it to summary text
                if unlock_summary:
                    summary += output_line

                # Job summary starts with line ->
                # Job {job_id} summary
                if output_line.startswith("Job") and "summary" in output_line:
                    unlock_summary = True

                if "AuthenticationFailed" in output_line:
                    job_info.error_msg = output_line

                if "Final Job Status:" in output_line:
                    job_info.final_job_status_msg = output_line.split(":")[-1].strip()

        except subprocess.CalledProcessError as e:
            # Extract detailed error from the CalledProcessError
            error_details = getattr(e, 'output', str(e))
            stderr_output = getattr(e, 'stderr', '')

            # Build comprehensive error message with operation context
            error_msg_parts = []

            # Operation context
            error_msg_parts.append(f"AzCopy {operation} failed")
            error_msg_parts.append(f"Source: {src}")
            error_msg_parts.append(f"Destination: {dest}")
            error_msg_parts.append(f"Exit code: {e.returncode}")

            # Check if the error is because of the sas token
            if type(dest) == AzRemoteSASLocation:
                token = str(dest.sas_token)
            elif type(src) == AzRemoteSASLocation:
                token = str(src.sas_token)
            else:
                token = ""

            token_expiry_flag = is_sas_token_session_expired(token)

            if token_expiry_flag == True:
                error_msg_parts.append("ROOT CAUSE: SAS token is expired")
                job_info.error_msg = "SAS token is expired"
            else:
                # Include detailed error output
                if error_details and error_details != str(e):
                    error_msg_parts.append(f"\nDetailed error:\n{error_details}")

                # Include stderr if different from output
                if stderr_output and stderr_output not in str(error_details):
                    error_msg_parts.append(f"\nStderr:\n{stderr_output}")

                # Set job_info error message (shorter version for field)
                job_info.error_msg = f"{operation} failed with exit code {e.returncode}"

                # Extract first line of actual error for job_info
                if error_details:
                    error_lines = [line.strip() for line in str(error_details).split('\n') if line.strip()]
                    # Find first line that looks like an error message
                    for line in error_lines:
                        if any(keyword in line.lower() for keyword in ['error', 'failed', 'cannot', 'unable']):
                            job_info.error_msg += f" - {line[:200]}"  # Limit length
                            break

            # Log the comprehensive error message
            full_error_msg = '\n'.join(error_msg_parts)
            logging.error("=" * 80)
            logging.error("AZCOPY OPERATION FAILED")
            logging.error("=" * 80)
            logging.error(full_error_msg)
            logging.error("=" * 80)

            job_info.completed = False
            job_info.full_error_details = full_error_msg  # Store for upstream propagation
            
        except Exception as e:
            # Handle other non-subprocess exceptions
            job_info.error_msg = str(e)
            job_info.completed = False

        # Get the final job summary info
        job_info = get_transfer_copy_summary_info(job_info, summary)

        if (
            job_info.final_job_status_msg == "Completed"
            or job_info.final_job_status_msg == "CompletedWithSkipped"
        ):
            job_info.completed = True
            # Log completion summary
            if isinstance(src, AzLocalLocation):
                logging.info(f"Azure upload completed: {src.path} -> {dest.path}")
            else:
                logging.info(f"Azure download completed: {src.path} -> {dest.path}")
        elif job_info.number_of_transfers_failed > 0:
            job_info.error_msg += "; Tranfers failed = {}".format(
                job_info.number_of_transfers_failed
            )
            job_info.completed = False
            raise Exception(job_info.error_msg)
        else:
            job_info.error_msg += "; Error while transferring data"
            job_info.completed = False
            raise Exception(job_info.error_msg)

        return job_info

    def copy_with_retry(
        self,
        src: Union[AzRemoteSASLocation, AzLocalLocation],
        dest: Union[AzRemoteSASLocation, AzLocalLocation],
        transfer_options: AzCopyOptions,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        backoff_factor: float = 2.0,
        enable_infinite_retry: bool = True,
        infinite_retry_interval: float = 300.0  # 5 minutes
    ) -> AzCopyJobInfo:
        """
        Copies data from source to destination with automatic retry on failure.

        Two-phase retry strategy:
        1. Fast retry phase: max_retries attempts with exponential backoff (2s, 4s, 8s)
        2. Slow retry phase: infinite retries with fixed interval (default 5 minutes)

        Args:
            src: Source location (local or remote)
            dest: Destination location (local or remote)
            transfer_options: Transfer options for azcopy
            max_retries: Maximum number of fast retry attempts (default: 3)
            retry_delay: Initial delay between fast retries in seconds (default: 2.0)
            backoff_factor: Multiplier for exponential backoff in fast phase (default: 2.0)
            enable_infinite_retry: Enable infinite slow retry after fast retries fail (default: True)
            infinite_retry_interval: Interval between slow retries in seconds (default: 300.0 = 5 minutes)

        Returns:
            AzCopyJobInfo with transfer results

        Raises:
            Exception: If non-retryable error occurs (e.g., SAS token expired, auth failed)
        """
        last_error = None
        current_delay = retry_delay
        attempt = 0

        # Phase 1: Fast retry with exponential backoff
        while attempt <= max_retries:
            try:
                # Log retry attempt if not first try
                if attempt > 0:
                    logging.info(f"[FAST RETRY] Attempt {attempt}/{max_retries} for transfer")

                # Attempt the copy operation
                result = self.copy(src, dest, transfer_options)

                # If successful, return the result
                # Check 'completed' attribute and that there were no failed transfers
                if result.completed and result.number_of_transfers_failed == 0:
                    if attempt > 0:
                        logging.info(f"Transfer succeeded on retry attempt {attempt}")
                    return result

                # If transfer failed but no exception, treat as error
                if not result.completed or result.number_of_transfers_failed > 0:
                    error_msg = result.error_msg if result.error_msg else f"Transfer failed: {result.number_of_transfers_failed} transfers failed"
                    raise Exception(error_msg)

            except Exception as e:
                last_error = e
                error_msg = str(e)

                # Check for specific error conditions that shouldn't be retried
                if "SAS token is expired" in error_msg:
                    logging.error("SAS token expired - cannot retry")
                    raise

                if "authentication failed" in error_msg.lower():
                    logging.error("Authentication failed - cannot retry")
                    raise

                # Log the error
                logging.warning(f"[FAST RETRY] Transfer attempt {attempt + 1} failed: {error_msg}")

                # If this was the last fast retry attempt
                if attempt == max_retries:
                    if enable_infinite_retry:
                        logging.warning(f"Fast retry phase completed ({max_retries + 1} attempts failed)")
                        logging.warning(f"Entering SLOW RETRY phase with {infinite_retry_interval}s interval (infinite retries)")
                        break  # Exit fast retry loop, enter slow retry phase
                    else:
                        logging.error(f"All {max_retries + 1} transfer attempts failed, giving up")
                        raise

                # Wait before retrying with exponential backoff
                logging.info(f"Waiting {current_delay:.1f} seconds before retry...")
                time.sleep(current_delay)
                current_delay *= backoff_factor
                attempt += 1

        # Phase 2: Slow retry with fixed interval (infinite loop if enabled)
        if enable_infinite_retry:
            slow_retry_count = 0
            while True:
                try:
                    slow_retry_count += 1
                    logging.info(f"[SLOW RETRY] Attempt {slow_retry_count} (interval: {infinite_retry_interval}s)")

                    # Attempt the copy operation
                    result = self.copy(src, dest, transfer_options)

                    # If successful, return the result
                    if result.completed and result.number_of_transfers_failed == 0:
                        logging.info(f"Transfer succeeded on slow retry attempt {slow_retry_count}")
                        return result

                    # If transfer failed but no exception, treat as error
                    if not result.completed or result.number_of_transfers_failed > 0:
                        error_msg = result.error_msg if result.error_msg else f"Transfer failed: {result.number_of_transfers_failed} transfers failed"
                        raise Exception(error_msg)

                except Exception as e:
                    last_error = e
                    error_msg = str(e)

                    # Check for non-retryable errors
                    if "SAS token is expired" in error_msg:
                        logging.error("SAS token expired - cannot retry")
                        raise

                    if "authentication failed" in error_msg.lower():
                        logging.error("Authentication failed - cannot retry")
                        raise

                    # Log the error
                    logging.warning(f"[SLOW RETRY] Transfer attempt {slow_retry_count} failed: {error_msg}")

                    # Wait before next slow retry
                    logging.info(f"Waiting {infinite_retry_interval:.0f} seconds before next retry...")
                    time.sleep(infinite_retry_interval)

        # This should not be reached, but just in case
        if last_error:
            raise last_error
        else:
            raise Exception("Transfer failed after all retry attempts")

    def sync(
        self,
        src: Union[AzRemoteSASLocation, AzLocalLocation],
        dest: Union[AzRemoteSASLocation, AzLocalLocation],
        transfer_options: AzSyncOptions,
    ) -> AzSyncJobInfo:
        """
        Syncs that data from source to destionation
        with the transfer options specified
        """
        # Generating the command to be used for subprocess
        cmd = [
            self.exe_to_use,
            "sync",
            str(src),
            str(dest),
        ] + transfer_options.get_options_list()

        # Creating AzSyncJobInfo object to store the job info
        job_info = AzSyncJobInfo()

        try:
            summary = ""
            # A boolean flag to be set as True when
            # azcopy starts sending summary information
            unlock_summary = False
            
            # Track progress for clean logging
            last_percent = -1

            for output_line in execute_command(cmd):
                # Suppress verbose output, will handle logging separately

                # Extracting the percent complete information from the
                # current output line and updating it in the job_info
                if "%" in output_line:

                    percent_expression = r"(?P<percent_complete>\d+\.\d+) %,"
                    transfer_match = re.match(percent_expression, output_line)

                    if transfer_match is not None:
                        transfer_info = transfer_match.groupdict()

                        job_info.percent_complete = float(
                            transfer_info["percent_complete"]
                        )
                        
                        # Log progress at 10% intervals
                        current_percent = int(job_info.percent_complete)
                        if current_percent >= last_percent + 10:
                            logging.info(f"Azure sync progress: {current_percent}%")
                            last_percent = current_percent

                # If azcopy has started sending summary then
                # appending it to summary text
                if unlock_summary:
                    summary += output_line.replace("(", "").replace(")", "")

                # Job summary starts with line ->
                # Job {job_id} summary
                output_line_cleaned = output_line.strip().lower()

                if (
                    output_line_cleaned.startswith("job")
                    and "summary" in output_line_cleaned
                ):
                    unlock_summary = True

                if "AuthenticationFailed" in output_line:
                    job_info.error_msg = output_line

                if "Final Job Status:" in output_line:
                    job_info.final_job_status_msg = output_line.split(":")[-1].strip()

        except Exception as e:
            job_info.completed = False

        # Get the final job summary info
        job_info = get_sync_summary_info(job_info, summary)

        if (
            job_info.final_job_status_msg == "Completed"
            or job_info.final_job_status_msg == "CompletedWithSkipped"
        ):
            job_info.completed = True
            # Log completion summary
            logging.info(f"Azure sync completed: {src.path} -> {dest.path}")
        elif job_info.number_of_copy_transfers_failed > 0:
            job_info.error_msg += "; Tranfers failed = {}".format(
                job_info.number_of_copy_transfers_failed
            )
            job_info.completed = False
            raise Exception(job_info.error_msg)
        else:
            job_info.error_msg += "; Error while transferring data"
            job_info.completed = False
            raise Exception(job_info.error_msg)

        return job_info

    def list(
        self,
        location: AzRemoteSASLocation,
        list_options: AzListOptions,
    ) -> AzListJobInfo:
        """
        Lists files and directories from a remote location
        with the list options specified
        """
        import json

        # Generating the command to be used for subprocess
        cmd = [
            self.exe_to_use,
            "list",
            str(location),
        ] + list_options.get_options_list()

        # Creating AzListJobInfo object to store the job info
        job_info = AzListJobInfo()
        output_lines = []

        try:
            # Collect output for processing
            file_list = []
            for output_line in execute_command(cmd):
                output_lines.append(output_line.rstrip())
                
                # Parse JSON lines for list operations
                if list_options.output_type == "json" and output_line.strip():
                    try:
                        json_obj = json.loads(output_line.strip())
                        if json_obj.get("MessageType") == "ListObject":
                            message_content = json_obj.get("MessageContent", "")
                            if message_content:
                                file_info = json.loads(message_content)
                                file_list.append(file_info.get("Path", ""))
                    except json.JSONDecodeError:
                        pass

                # Check for authentication errors
                if "AuthenticationFailed" in output_line:
                    job_info.error_msg = output_line
                    job_info.completed = False
                    raise Exception(job_info.error_msg)
            
            # Print formatted output for list operations
            if file_list:
                logging.debug(f"Azure Storage: Found {len(file_list)} items:")

            # Join all output lines
            job_info.output_text = "\n".join(output_lines)

            # If output type is JSON, try to parse it
            if list_options.output_type == "json":
                try:
                    # AzCopy returns NDJSON format (one JSON object per line)
                    items = []
                    for line in output_lines:
                        line = line.strip()
                        if line and line.startswith('{') and line.endswith('}'):
                            try:
                                json_obj = json.loads(line)
                                # Extract the actual file info from MessageContent if it's a ListObject
                                if json_obj.get("MessageType") == "ListObject":
                                    message_content = json_obj.get("MessageContent", "")
                                    if message_content:
                                        file_info = json.loads(message_content)
                                        items.append(file_info)
                                elif json_obj.get("MessageType") != "EndOfJob":
                                    # Include other non-EndOfJob message types
                                    items.append(json_obj)
                            except json.JSONDecodeError:
                                continue
                    job_info.items = items
                except Exception:
                    # If JSON parsing fails, keep the raw text
                    pass

            job_info.completed = True
            job_info.final_job_status_msg = "Completed"

        except Exception as e:
            if job_info.error_msg == "":
                job_info.error_msg = str(e)
            job_info.completed = False
            raise Exception(job_info.error_msg)

        return job_info

    def remove(
        self,
        location: AzRemoteSASLocation,
        remove_options: AzRemoveOptions,
    ) -> AzRemoveJobInfo:
        """
        Removes files and directories from the remote location
        with the remove options specified
        """
        import re

        # Log start of deletion
        logging.info(f"Azure remove started: {location.path}")

        # Generating the command to be used for subprocess
        cmd = [
            self.exe_to_use,
            "remove",
            str(location),
        ] + remove_options.get_options_list()

        # Creating AzRemoveJobInfo object to store the job info
        job_info = AzRemoveJobInfo()

        try:
            summary = ""
            # A boolean flag to be set as True when
            # azcopy starts sending summary information
            unlock_summary = False

            # Track progress for clean logging
            last_percent = -1

            for output_line in execute_command(cmd):
                # Suppress verbose output, will handle logging separately

                # Extracting the percent complete information from the
                # current output line and updating it in the job_info
                if "%" in output_line:

                    percent_expression = r"(?P<percent_complete>\d+\.\d+) %,"
                    transfer_match = re.match(percent_expression, output_line)

                    if transfer_match is not None:
                        transfer_info = transfer_match.groupdict()

                        job_info.percent_complete = float(
                            transfer_info["percent_complete"]
                        )

                        # Only log progress for large operations (skip for quick deletes)
                        current_percent = int(job_info.percent_complete)
                        if current_percent >= last_percent + 20:  # Log every 20% instead of 10%
                            logging.debug(f"Azure remove progress: {current_percent}%")
                            last_percent = current_percent

                # If azcopy has started sending summary then
                # appending it to summary text
                if unlock_summary:
                    summary += output_line

                # Job summary starts with line ->
                # Job {job_id} summary
                if output_line.startswith("Job") and "summary" in output_line:
                    unlock_summary = True

                if "AuthenticationFailed" in output_line:
                    job_info.error_msg = output_line

                if "Final Job Status:" in output_line:
                    job_info.final_job_status_msg = output_line.split(":")[-1].strip()

        except Exception as e:
            # Checking if the error is because of the sas token
            token = str(location.sas_token)
            token_expiry_flag = is_sas_token_session_expired(token)

            if token_expiry_flag == True:
                job_info.error_msg = "SAS token is expired"
            else:
                job_info.error_msg = str(e)

            job_info.completed = False

        # Get the final job summary info
        job_info = get_remove_summary_info(job_info, summary)

        if (
            job_info.final_job_status_msg == "Completed"
            or job_info.final_job_status_msg == "CompletedWithSkipped"
        ):
            job_info.completed = True
            # Log completion
            logging.info(f"Azure remove completed: {location.path}")
        elif job_info.number_of_removals_failed > 0:
            job_info.error_msg += "; Removals failed = {}".format(
                job_info.number_of_removals_failed
            )
            job_info.completed = False
            raise Exception(job_info.error_msg)
        else:
            job_info.error_msg += "; Error while removing data"
            job_info.completed = False
            raise Exception(job_info.error_msg)

        return job_info

