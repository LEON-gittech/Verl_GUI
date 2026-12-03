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


from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

from ..py_functional import is_package_available


if is_package_available("wandb"):
    import wandb  # type: ignore
    import os
    wandb_api_key = os.getenv("WANDB_API_KEY")
    if wandb_api_key:
        wandb.login(key=wandb_api_key)

if is_package_available("swanlab"):
    import swanlab  # type: ignore


@dataclass
class GenerationLogger(ABC):
    @abstractmethod
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None: ...


@dataclass
class ConsoleGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        for inp, out, lab, score in samples:
            print(f"[prompt] {inp}\n[output] {out}\n[ground_truth] {lab}\n[score] {score}\n")


@dataclass
class WandbGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        # Create column names for all samples
        columns = ["step"] + sum(
            [[f"input_{i + 1}", f"output_{i + 1}", f"label_{i + 1}", f"score_{i + 1}"] for i in range(len(samples))],
            [],
        )

        if not hasattr(self, "validation_table"):
            # Initialize the table on first call
            self.validation_table = wandb.Table(columns=columns)

        # Create a new table with same columns and existing data
        # Workaround for https://github.com/wandb/wandb/issues/2981#issuecomment-1997445737
        new_table = wandb.Table(columns=columns, data=self.validation_table.data)

        # Add new row with all data
        row_data = [step]
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)
        wandb.log({"val/generations": new_table}, step=step)
        self.validation_table = new_table


@dataclass
class SwanlabGenerationLogger(GenerationLogger):
    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        swanlab_text_list = []
        for i, sample in enumerate(samples):
            row_text = "\n\n---\n\n".join(
                (f"input: {sample[0]}", f"output: {sample[1]}", f"label: {sample[2]}", f"score: {sample[3]}")
            )
            swanlab_text_list.append(swanlab.Text(row_text, caption=f"sample {i + 1}"))

        swanlab.log({"val/generations": swanlab_text_list}, step=step)


GEN_LOGGERS = {
    "console": ConsoleGenerationLogger,
    "wandb": WandbGenerationLogger,
    "swanlab": SwanlabGenerationLogger,
}


@dataclass
class AggregateGenerationsLogger:
    def __init__(self, loggers: List[str]):
        self.loggers: List[GenerationLogger] = []

        for logger in loggers:
            if logger in GEN_LOGGERS:
                self.loggers.append(GEN_LOGGERS[logger]())

    def log(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        for logger in self.loggers:
            logger.log(samples, step)


# ============================================================
# Rollout Trajectory Logging (wandb only - with per-step text)
# ============================================================

@dataclass
class RolloutTrajectoryLogger(ABC):
    @abstractmethod
    def log_trajectories(self, trajectories: List[dict], step: int) -> None:
        """Log rollout trajectories - one row per trace.

        Table organization:
        - Group by task_id in wandb UI
        - Each row = one trace with instruction + all responses concatenated

        Args:
            trajectories: List of trajectory dicts, each containing:
                - task_id: str - task identifier (group level)
                - trace_idx: int - trajectory index within group
                - reward: float - trajectory reward
                - eval_result: float - evaluation result (0 or 1)
                - is_expert: bool - whether this is an expert/off-policy trace
                - steps: List[dict] - per-step data with:
                    - step_idx: int
                    - input_text: str - detokenized input (step 0 = instruction)
                    - response_text: str - detokenized response
                    - logprob: float - step average logprob
                    - entropy: float - step average entropy
            step: Training step number

        Logged columns:
            - instruction: shared prefix from step 0 input
            - responses: "[Step 0] resp0 [Step 1] resp1 ..." concatenated
            - step_logprobs/step_entropies: per-step values as formatted string
        """
        ...


@dataclass
class WandbRolloutLogger(RolloutTrajectoryLogger):
    """Log rollout trajectories to wandb table - one row per trace.

    Organization:
    - One row per TRACE (not per step)
    - instruction: shared prefix (from step 0 input)
    - responses: all step responses with markers [Step 0] ... [Step 1] ...
    - Per-step logprob/entropy as formatted string
    """

    def __init__(self):
        self.rollout_table = None

    def log_trajectories(self, trajectories: List[dict], step: int) -> None:
        if not trajectories:
            return

        # Columns: one row per trace
        columns = [
            "train_step",       # Training step
            "task_id",          # Task identifier (group level)
            "trace_idx",        # Trajectory index within group
            "num_steps",        # Number of steps in trace
            "reward",           # Trajectory reward
            "eval_result",      # Evaluation result (0/1)
            "policy_type",      # "on-policy" or "off-policy"
            "avg_logprob",      # Trace average logprob
            "avg_entropy",      # Trace average entropy
            "instruction",      # Shared instruction (from step 0 input)
            "responses",        # All responses: [Step 0] resp0 [Step 1] resp1 ...
            "step_logprobs",    # Per-step logprobs: "step0: -1.23, step1: -2.34, ..."
            "step_entropies",   # Per-step entropies: "step0: 0.45, step1: 0.56, ..."
        ]

        if self.rollout_table is None:
            self.rollout_table = wandb.Table(columns=columns)

        # Create new table with existing data (workaround for wandb issue)
        new_table = wandb.Table(columns=columns, data=self.rollout_table.data)

        for traj in trajectories:
            policy_type = "off-policy" if traj.get("is_expert", False) else "on-policy"
            task_id = str(traj.get("task_id", ""))
            trace_idx = traj.get("trace_idx", 0)
            reward = traj.get("reward", 0.0)
            eval_result = traj.get("eval_result", 0.0)

            steps = traj.get("steps", [])
            num_steps = len(steps)

            # Extract instruction from step 0's input (shared prefix)
            instruction = ""
            if steps and steps[0].get("input_text"):
                instruction = steps[0].get("input_text", "")

            # Concatenate all responses with step markers
            responses_parts = []
            step_logprobs_parts = []
            step_entropies_parts = []
            total_logprob = 0.0
            total_entropy = 0.0

            for step_data in steps:
                step_idx = step_data.get("step_idx", 0)
                response = step_data.get("response_text", "")
                logprob = step_data.get("logprob", 0.0)
                entropy = step_data.get("entropy", 0.0)

                responses_parts.append(f"[Step {step_idx}] {response}")
                step_logprobs_parts.append(f"step{step_idx}: {logprob:.3f}")
                step_entropies_parts.append(f"step{step_idx}: {entropy:.3f}")
                total_logprob += logprob
                total_entropy += entropy

            responses = "\n\n".join(responses_parts) if responses_parts else ""
            step_logprobs = ", ".join(step_logprobs_parts) if step_logprobs_parts else ""
            step_entropies = ", ".join(step_entropies_parts) if step_entropies_parts else ""
            avg_logprob = total_logprob / num_steps if num_steps > 0 else 0.0
            avg_entropy = total_entropy / num_steps if num_steps > 0 else 0.0

            row = [
                step,
                task_id,
                trace_idx,
                num_steps,
                reward,
                eval_result,
                policy_type,
                avg_logprob,
                avg_entropy,
                instruction,
                responses,
                step_logprobs,
                step_entropies,
            ]
            new_table.add_data(*row)

        wandb.log({"rollout/trajectories": new_table}, step=step)
        self.rollout_table = new_table


# Only wandb supports rich table logging
ROLLOUT_LOGGERS = {
    "wandb": WandbRolloutLogger,
}


@dataclass
class AggregateRolloutLogger:
    def __init__(self, loggers: List[str]):
        self.loggers: List[RolloutTrajectoryLogger] = []

        # Only use wandb for rollout table logging
        for logger in loggers:
            if logger in ROLLOUT_LOGGERS:
                self.loggers.append(ROLLOUT_LOGGERS[logger]())

    def log_trajectories(self, trajectories: List[dict], step: int) -> None:
        for logger in self.loggers:
            logger.log_trajectories(trajectories, step)


# ============================================================
# Probability Histogram Logging (LUFFY Analysis)
# ============================================================

class ProbHistogramLogger:
    """Log token probability distribution histograms for LUFFY analysis.

    For each task, generates a comparison figure showing:
    - On-policy trace: prob distribution across all tokens for each step
    - Off-policy trace (if exists): prob distribution for comparison

    Figure layout (per task):
    ┌─────────────────────────────────────────────────────────┐
    │ Task: {task_id}  |  Train Step: {global_step}           │
    ├─────────────────────────────────────────────────────────┤
    │  On-Policy Trace (reward=X)  │  Off-Policy Trace (r=Y)  │
    ├──────────────────────────────┼──────────────────────────┤
    │  Step 0: [histogram]         │  Step 0: [histogram]     │
    │  Step 1: [histogram]         │  Step 1: [histogram]     │
    └──────────────────────────────┴──────────────────────────┘
    """

    def __init__(self, logger_backend: str = "wandb"):
        self.backend = logger_backend
        # Lazy import matplotlib to avoid import issues
        self._plt = None
        self._np = None
        # Table for accumulating distribution statistics
        self.prob_dist_table = None

    def _get_matplotlib(self):
        if self._plt is None:
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend
            import matplotlib.pyplot as plt
            self._plt = plt
        return self._plt

    def _get_numpy(self):
        if self._np is None:
            import numpy as np
            self._np = np
        return self._np

    def log_task_histograms(
        self,
        task_prob_data: dict,
        global_step: int,
        max_tasks: int = 10
    ) -> None:
        """Generate and log histogram figures for each task.

        Args:
            task_prob_data: Dict[task_id, Dict] where each task has:
                - "on_policy": {
                    "trace_idx": int,
                    "reward": float,
                    "steps": [{"step_idx": int, "probs": List[float]}, ...]
                  }
                - "off_policy": Optional, same structure as on_policy
            global_step: Current training step
            max_tasks: Maximum number of tasks to log (to limit overhead)
        """
        if not task_prob_data:
            return

        plt = self._get_matplotlib()

        # Limit number of tasks to log
        task_ids = list(task_prob_data.keys())[:max_tasks]

        for task_id in task_ids:
            data = task_prob_data[task_id]
            try:
                fig = self._create_comparison_figure(task_id, data, global_step)
                if fig is not None:
                    if self.backend == "wandb":
                        wandb.log({f"prob_hist/task_{task_id}": wandb.Image(fig)}, step=global_step)
                    plt.close(fig)
            except Exception as e:
                print(f"[ProbHistogramLogger] Error creating figure for task {task_id}: {e}")
                continue

        # Log distribution statistics table
        if self.backend == "wandb":
            self._log_distribution_table(task_prob_data, global_step, task_ids)

    def _create_comparison_figure(self, task_id: str, data: dict, global_step: int):
        """Create matplotlib figure comparing on-policy vs off-policy prob distributions.

        Args:
            task_id: Task identifier
            data: Dict with "on_policy" and optional "off_policy" keys
            global_step: Current training step

        Returns:
            matplotlib.figure.Figure or None if no data
        """
        plt = self._get_matplotlib()
        np = self._get_numpy()

        on_policy = data.get("on_policy")
        off_policy = data.get("off_policy")

        if on_policy is None:
            return None

        on_steps = on_policy.get("steps", [])
        if not on_steps:
            return None

        num_steps = len(on_steps)
        has_off_policy = off_policy is not None and off_policy.get("steps")

        # Figure layout: num_steps rows x (1 or 2) columns
        ncols = 2 if has_off_policy else 1
        fig, axes = plt.subplots(num_steps, ncols, figsize=(6 * ncols, 3 * num_steps))

        # Handle single row case
        if num_steps == 1:
            axes = np.array([axes])
        if ncols == 1:
            axes = axes.reshape(-1, 1)

        # Title
        on_reward = on_policy.get("reward", 0.0)
        title = f"Task: {task_id}  |  Train Step: {global_step}"
        fig.suptitle(title, fontsize=14, fontweight='bold')

        # Plot on-policy histograms (left column)
        for step_idx, step_data in enumerate(on_steps):
            ax = axes[step_idx, 0]
            probs = step_data.get("probs", [])

            if probs:
                ax.hist(probs, bins=50, range=(0, 1), alpha=0.7, color='blue', edgecolor='black')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Token Count')

                # Add mean and median annotations
                mean_prob = np.mean(probs)
                median_prob = np.median(probs)
                ax.axvline(mean_prob, color='red', linestyle='--', label=f'Mean: {mean_prob:.3f}')
                ax.axvline(median_prob, color='green', linestyle=':', label=f'Median: {median_prob:.3f}')
                ax.legend(fontsize=8)

            step_title = f"On-Policy Step {step_idx}"
            if step_idx == 0:
                step_title += f" (reward={on_reward:.2f})"
            ax.set_title(step_title, fontsize=10)
            ax.set_xlim(0, 1)

        # Plot off-policy histograms (right column) if exists
        if has_off_policy:
            off_steps = off_policy.get("steps", [])
            off_reward = off_policy.get("reward", 0.0)

            for step_idx in range(num_steps):
                ax = axes[step_idx, 1]

                if step_idx < len(off_steps):
                    step_data = off_steps[step_idx]
                    probs = step_data.get("probs", [])

                    if probs:
                        ax.hist(probs, bins=50, range=(0, 1), alpha=0.7, color='orange', edgecolor='black')
                        ax.set_xlabel('Probability')
                        ax.set_ylabel('Token Count')

                        # Add mean and median annotations
                        mean_prob = np.mean(probs)
                        median_prob = np.median(probs)
                        ax.axvline(mean_prob, color='red', linestyle='--', label=f'Mean: {mean_prob:.3f}')
                        ax.axvline(median_prob, color='green', linestyle=':', label=f'Median: {median_prob:.3f}')
                        ax.legend(fontsize=8)

                    step_title = f"Off-Policy Step {step_idx}"
                    if step_idx == 0:
                        step_title += f" (reward={off_reward:.2f})"
                    ax.set_title(step_title, fontsize=10)
                else:
                    ax.set_visible(False)

                ax.set_xlim(0, 1)

        plt.tight_layout()
        return fig

    def _log_distribution_table(
        self,
        task_prob_data: dict,
        global_step: int,
        task_ids: list
    ) -> None:
        """Log probability distribution histogram data as a wandb Table.

        Table columns:
        - train_step: Training step number
        - task_id: Task identifier
        - policy_type: "on-policy" or "off-policy"
        - step_idx: Step index within trajectory
        - reward: Trajectory reward
        - num_tokens: Number of tokens in step
        - mean_prob: Mean probability
        - median_prob: Median probability
        - histogram_counts: JSON string of 50 bin counts (bins: 0-1, same as figure)
        - histogram_bins: JSON string of 51 bin edges
        """
        import json
        np = self._get_numpy()

        columns = [
            "train_step",
            "task_id",
            "policy_type",
            "step_idx",
            "reward",
            "num_tokens",
            "mean_prob",
            "median_prob",
            "histogram_counts",
            "histogram_bins",
        ]

        # Initialize table if first call
        if self.prob_dist_table is None:
            self.prob_dist_table = wandb.Table(columns=columns)

        # Create new table with existing data (workaround for wandb table immutability)
        table = wandb.Table(columns=columns, data=self.prob_dist_table.data)

        # Histogram parameters (same as figure: 50 bins, range 0-1)
        n_bins = 50
        bin_range = (0, 1)

        for task_id in task_ids:
            data = task_prob_data[task_id]

            # Process on-policy data
            on_policy = data.get("on_policy")
            if on_policy:
                on_reward = on_policy.get("reward", 0.0)
                for step_data in on_policy.get("steps", []):
                    step_idx = step_data.get("step_idx", 0)
                    probs = step_data.get("probs", [])
                    if probs:
                        probs_arr = np.array(probs)
                        # Compute histogram (same params as figure)
                        counts, bin_edges = np.histogram(probs_arr, bins=n_bins, range=bin_range)
                        table.add_data(
                            global_step,
                            str(task_id),
                            "on-policy",
                            step_idx,
                            on_reward,
                            len(probs),
                            float(np.mean(probs_arr)),
                            float(np.median(probs_arr)),
                            json.dumps(counts.tolist()),
                            json.dumps(bin_edges.tolist()),
                        )

            # Process off-policy data
            off_policy = data.get("off_policy")
            if off_policy:
                off_reward = off_policy.get("reward", 0.0)
                for step_data in off_policy.get("steps", []):
                    step_idx = step_data.get("step_idx", 0)
                    probs = step_data.get("probs", [])
                    if probs:
                        probs_arr = np.array(probs)
                        # Compute histogram (same params as figure)
                        counts, bin_edges = np.histogram(probs_arr, bins=n_bins, range=bin_range)
                        table.add_data(
                            global_step,
                            str(task_id),
                            "off-policy",
                            step_idx,
                            off_reward,
                            len(probs),
                            float(np.mean(probs_arr)),
                            float(np.median(probs_arr)),
                            json.dumps(counts.tolist()),
                            json.dumps(bin_edges.tolist()),
                        )

        wandb.log({"prob_hist/distribution_table": table}, step=global_step)
        self.prob_dist_table = table  # Store for accumulation
