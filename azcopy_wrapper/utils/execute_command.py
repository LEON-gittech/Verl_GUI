import os
import subprocess
import logging

from typing import List, Generator


def execute_command(cmd: List[str]) -> Generator[str, None, None]:
    """
    Executes a command while simultaneously sending output.
    Captures both stdout and stderr for comprehensive error reporting.
    """
    # Use debug level for verbose command logging
    logging.debug(f"Executing azcopy command: {' '.join(cmd)}")

    popen = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        env=os.environ.copy(),
    )

    # Collect all stdout lines for error reporting
    stdout_lines = []
    stderr_lines = []

    if popen.stdout is not None:
        for stdout_line in iter(popen.stdout.readline, ""):
            stdout_lines.append(stdout_line.rstrip())
            yield stdout_line

        popen.stdout.close()

        # Read stderr after stdout is complete
        if popen.stderr is not None:
            stderr_output = popen.stderr.read()
            if stderr_output:
                stderr_lines = [line.rstrip() for line in stderr_output.split('\n') if line.strip()]
            popen.stderr.close()

        return_code = popen.wait()

        if return_code:
            # Build comprehensive error message with context
            error_parts = []
            error_parts.append(f"Command failed with exit code {return_code}")
            error_parts.append(f"Command: {' '.join(cmd)}")

            # Include relevant stdout context (last 10 lines)
            if stdout_lines:
                relevant_stdout = stdout_lines[-10:]
                error_parts.append("\nLast stdout output:")
                error_parts.extend(f"  {line}" for line in relevant_stdout if line.strip())

            # Include all stderr output
            if stderr_lines:
                error_parts.append("\nStderr output:")
                error_parts.extend(f"  {line}" for line in stderr_lines if line.strip())

            # Extract specific error patterns from azcopy
            error_keywords = []
            for line in stdout_lines + stderr_lines:
                line_lower = line.lower()
                if any(keyword in line_lower for keyword in [
                    'error', 'failed', 'cannot', 'unable', 'denied',
                    'authentication', 'timeout', 'not found', 'no such'
                ]):
                    error_keywords.append(line.strip())

            if error_keywords:
                error_parts.append("\nKey error messages:")
                # Deduplicate and limit to 5 most relevant errors
                seen = set()
                count = 0
                for err in error_keywords:
                    if err not in seen and count < 5:
                        error_parts.append(f"  - {err}")
                        seen.add(err)
                        count += 1

            full_error_msg = '\n'.join(error_parts)

            # Log the detailed error for debugging
            logging.error("=" * 80)
            logging.error("AzCopy Command Failed")
            logging.error("=" * 80)
            logging.error(full_error_msg)
            logging.error("=" * 80)

            # Create exception with detailed error message
            exc = subprocess.CalledProcessError(return_code, cmd)
            exc.output = full_error_msg
            exc.stderr = '\n'.join(stderr_lines) if stderr_lines else ""
            raise exc
