import os
import glob
import logging
from typing import Dict, Optional

logger = logging.getLogger("desktopenv.injection_handler")


class PromptInjectionHandler:
    """
    Handler for injecting additional context into prompts.
    Supports multiple injection methods including plan injection with progress tracking.
    """

    def __init__(
        self,
        injection_method: str = "plan",
        plan_dir_path: str = "./plan",
        **kwargs
    ):
        """
        Initialize the PromptInjectionHandler.

        Args:
            injection_method: The injection method to use ("plan", "cot", etc.)
            plan_dir_path: Path to directory containing plan files
            **kwargs: Additional configuration for future injection methods
        """
        self.injection_method = injection_method
        self.plan_dir_path = plan_dir_path
        self.config = kwargs

        # Plan storage
        self.plan_text = None
        self.plan_loaded = False

        # Validate injection method
        supported_methods = ["plan", "none"]  # Add more methods as implemented
        if self.injection_method not in supported_methods:
            logger.warning(
                f"Unsupported injection method '{injection_method}'. "
                f"Supported methods: {supported_methods}. Using 'none'."
            )
            self.injection_method = "none"

    def inject(self, instruction: str, obs: Dict) -> str:
        """
        Main injection method that routes to specific injection strategies.

        Args:
            instruction: Original task instruction
            obs: Observation dictionary containing metadata

        Returns:
            Enhanced instruction with injected content
        """
        if self.injection_method == "none":
            return instruction

        if self.injection_method == "plan":
            return self._inject_plan(instruction, obs)

        # Add more injection methods here in the future
        # elif self.injection_method == "cot":
        #     return self._inject_cot(instruction, obs)

        return instruction

    def _inject_plan(self, instruction: str, obs: Dict) -> str:
        """
        Inject step-by-step plan into the instruction with progress tracking.

        Args:
            instruction: Original task instruction
            obs: Observation dictionary containing task metadata

        Returns:
            Instruction enhanced with plan steps and progress status
        """
        # Extract task_id and app_name from observation
        task_id = self._extract_task_id(obs)
        app_name = self._extract_app_name(obs)
        current_step_num = obs.get('current_step', 1)

        if not task_id:
            logger.debug("No task_id found in observation, skipping plan injection")
            return instruction

        # Load plan for the task at every step
        plan_text = self._load_plan_for_task(task_id, app_name)

        if plan_text:
            # Simply append the plan to the instruction
            enhanced_instruction = (
                f"{instruction}\n\n"
                f"{plan_text}"
            )
            logger.info(f"Injected plan for task {task_id}, step {current_step_num}")
            return enhanced_instruction
        else:
            logger.info(f"No plan found for task {task_id}, using original instruction")
            return instruction

    def _extract_task_id(self, obs: Dict) -> Optional[str]:
        """
        Extract task ID from observation metadata.

        Args:
            obs: Observation dictionary

        Returns:
            Task ID string or None if not found
        """
        # Direct task_id field
        if "task_id" in obs:
            return obs["task_id"]

        # Check in task_metadata
        if "task_metadata" in obs and isinstance(obs["task_metadata"], dict):
            if "task_id" in obs["task_metadata"]:
                return obs["task_metadata"]["task_id"]

        # Check in meta field (common in some implementations)
        if "meta" in obs and isinstance(obs["meta"], dict):
            if "task_id" in obs["meta"]:
                return obs["meta"]["task_id"]

        return None

    def _extract_app_name(self, obs: Dict) -> Optional[str]:
        """
        Extract application name from observation metadata.

        Args:
            obs: Observation dictionary

        Returns:
            Application name string or None if not found
        """
        # Direct app_name field
        if "app_name" in obs:
            return obs["app_name"]

        # Check in task_metadata
        if "task_metadata" in obs and isinstance(obs["task_metadata"], dict):
            if "app_name" in obs["task_metadata"]:
                return obs["task_metadata"]["app_name"]

        # Check in meta field
        if "meta" in obs and isinstance(obs["meta"], dict):
            if "app_name" in obs["meta"]:
                return obs["meta"]["app_name"]

        return None

    def _load_plan_for_task(
        self,
        task_id: str,
        app_name: Optional[str] = None
    ) -> Optional[str]:
        """
        Load plan content for a specific task from the plan directory.

        Args:
            task_id: The task identifier
            app_name: Optional application name to narrow search

        Returns:
            Plan content string or None if not found
        """
        if not self.plan_dir_path or not os.path.exists(self.plan_dir_path):
            logger.warning(f"Plan directory does not exist: {self.plan_dir_path}")
            return None

        # Build search pattern
        if app_name:
            # Search in specific app directory
            pattern = os.path.join(self.plan_dir_path, app_name, f"{task_id}.txt")
        else:
            # Search in all app directories
            pattern = os.path.join(self.plan_dir_path, "*", f"{task_id}.txt")

        # Find matching plan files
        matching_files = glob.glob(pattern)

        if not matching_files:
            logger.debug(f"No plan file found for task_id: {task_id}")
            return None

        # Use the first matching file
        plan_file = matching_files[0]

        try:
            with open(plan_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()

            # Parse the plan content
            lines = content.split('\n')

            # Skip the "Task:" line if present
            if lines and lines[0].startswith("Task:"):
                # Return only the numbered steps (skip Task line and empty line)
                plan_steps = '\n'.join(lines[2:]) if len(lines) > 2 else ""
                return plan_steps.strip()

            # Return content as-is if no Task header
            return content

        except Exception as e:
            logger.error(f"Failed to load plan file {plan_file}: {e}")
            return None


    def reset(self):
        """
        Reset the handler for a new task.
        """
        self.plan_text = None
        self.plan_loaded = False
        logger.info("Injection handler reset")

    def set_injection_method(self, method: str):
        """
        Change the injection method at runtime.

        Args:
            method: New injection method to use
        """
        self.injection_method = method
        logger.info(f"Injection method changed to: {method}")
