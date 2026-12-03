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
"""
A unified tracking interface that supports logging data to different backend
"""

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

from torch.utils.tensorboard import SummaryWriter

from ..py_functional import convert_dict_to_str, flatten_dict, is_package_available, unflatten_dict
from .gen_logger import AggregateGenerationsLogger, AggregateRolloutLogger, ProbHistogramLogger


if is_package_available("mlflow"):
    import mlflow  # type: ignore


if is_package_available("wandb"):
    import wandb  # type: ignore


if is_package_available("swanlab"):
    import swanlab  # type: ignore


class Logger(ABC):
    @abstractmethod
    def __init__(self, config: Dict[str, Any]) -> None: ...

    @abstractmethod
    def log(self, data: Dict[str, Any], step: int) -> None: ...

    def finish(self) -> None:
        pass


class ConsoleLogger(Logger):
    def __init__(self, config: Dict[str, Any]) -> None:
        print("Config\n" + convert_dict_to_str(config))

    def log(self, data: Dict[str, Any], step: int) -> None:
        print(f"Step {step}\n" + convert_dict_to_str(unflatten_dict(data)))


class MlflowLogger(Logger):
    def __init__(self, config: Dict[str, Any]) -> None:
        mlflow.start_run(run_name=config["storage"]["experiment_prefix"])
        mlflow.log_params(flatten_dict(config))

    def log(self, data: Dict[str, Any], step: int) -> None:
        mlflow.log_metrics(metrics=data, step=step)


class TensorBoardLogger(Logger):
    def __init__(self, config: Dict[str, Any]) -> None:
        tensorboard_dir = os.getenv("TENSORBOARD_DIR", "tensorboard_log")
        os.makedirs(tensorboard_dir, exist_ok=True)
        print(f"Saving tensorboard log to {tensorboard_dir}.")
        self.writer = SummaryWriter(tensorboard_dir)
        self.writer.add_hparams(flatten_dict(config))

    def log(self, data: Dict[str, Any], step: int) -> None:
        for key, value in data.items():
            self.writer.add_scalar(key, value, step)

    def finish(self):
        self.writer.close()


class WandbLogger(Logger):
    def __init__(self, config: Dict[str, Any]) -> None:
        # Support resuming existing run by ID
        wandb_run_id = config["trainer"].get("wandb_run_id", None)

        if wandb_run_id:
            # Resume existing run
            print(f"WandB: Resuming existing run with ID: {wandb_run_id}")
            wandb.init(
                project=config["trainer"]["project_name"],
                name=config["storage"]["experiment_prefix"],
                id=wandb_run_id,
                resume="must",  # Must resume, fail if run doesn't exist
                config=config,
            )
        else:
            # Create new run
            print(f"WandB: Creating new run")
            wandb.init(
                project=config["trainer"]["project_name"],
                name=config["storage"]["experiment_prefix"],
                config=config,
            )

    def log(self, data: Dict[str, Any], step: int) -> None:
        wandb.log(data=data, step=step)

    def finish(self) -> None:
        wandb.finish()


class SwanlabLogger(Logger):
    def __init__(self, config: Dict[str, Any]) -> None:
        swanlab_key = os.getenv("SWANLAB_API_KEY")
        swanlab_dir = os.getenv("SWANLAB_DIR", "swanlab_log")
        swanlab_mode = os.getenv("SWANLAB_MODE", "cloud")
        if swanlab_key:
            # Add retry logic for SwanLab login to handle connection issues
            import time
            import requests
            
            max_retries = 3
            retry_delay = 5  # seconds
            
            for attempt in range(max_retries):
                try:
                    swanlab.login(swanlab_key)
                    print(f"SwanLab login successful on attempt {attempt + 1}")
                    break
                except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as e:
                    if attempt < max_retries - 1:
                        print(f"SwanLab login attempt {attempt + 1} failed: {e}")
                        print(f"Retrying in {retry_delay} seconds...")
                        time.sleep(retry_delay)
                    else:
                        print(f"SwanLab login failed after {max_retries} attempts")
                        print("Proceeding without SwanLab logging")
                        # Don't raise - allow training to continue without SwanLab
                        return

        swanlab.init(
            project=config["trainer"]["project_name"],
            experiment_name=config["storage"]["experiment_prefix"],
            config={"UPPERFRAMEWORK": "EasyR1", "FRAMEWORK": "veRL", **config},
            logdir=swanlab_dir,
            mode=swanlab_mode,
        )

    def log(self, data: Dict[str, Any], step: int) -> None:
        swanlab.log(data=data, step=step)

    def finish(self) -> None:
        swanlab.finish()


LOGGERS = {
    "wandb": WandbLogger,
    "mlflow": MlflowLogger,
    "tensorboard": TensorBoardLogger,
    "console": ConsoleLogger,
    "swanlab": SwanlabLogger,
}


class Tracker:
    def __init__(self, loggers: Union[str, List[str]] = "console", config: Optional[Dict[str, Any]] = None):
        if isinstance(loggers, str):
            loggers = [loggers]

        self.loggers: List[Logger] = []
        for logger in loggers:
            if logger not in LOGGERS:
                raise ValueError(f"{logger} is not supported.")

            self.loggers.append(LOGGERS[logger](config))

        self.gen_logger = AggregateGenerationsLogger(loggers)
        self.rollout_logger = AggregateRolloutLogger(loggers)

        # Probability histogram logger (only wandb supports this)
        self.prob_histogram_logger = ProbHistogramLogger(
            logger_backend="wandb" if "wandb" in loggers else None
        )

        # Expert trace table for accumulation across steps
        self.expert_trace_table = None

    def log(self, data: Dict[str, Any], step: int) -> None:
        for logger in self.loggers:
            logger.log(data=data, step=step)

    def log_generation(self, samples: List[Tuple[str, str, str, float]], step: int) -> None:
        self.gen_logger.log(samples, step)

    def log_rollout_trajectories(self, trajectories: List[Dict[str, Any]], step: int) -> None:
        """Log rollout trajectories with reward, entropy, logprob.

        Args:
            trajectories: List of trajectory dicts, each containing:
                - task_id: str - task identifier
                - trace_idx: int - trajectory index
                - reward: float - trajectory reward
                - eval_result: float - evaluation result
                - avg_entropy: float - average entropy per token
                - avg_logprob: float - average log probability per token
                - is_expert: bool - whether this is an expert/off-policy trace
                - response_text: str (optional) - response text
            step: Training step number
        """
        self.rollout_logger.log_trajectories(trajectories, step)

    def log_expert_task_traces(self, expert_traces: List[Dict[str, Any]], step: int) -> None:
        """Log expert hashmap update traces to WandB table.

        Logs to 'expert_hashmap_updates/trace_details_table' table.
        Uses the same trajectory format as log_rollout_trajectories.

        Args:
            expert_traces: List of trajectory dicts with fields:
                - task_id: str
                - reward: float
                - eval_result: float
                - steps: List[Dict] with step_idx, response_text, logprob, entropy
            step: Training step number
        """
        try:
            import wandb
            if not hasattr(wandb, 'Table') or wandb.run is None:
                return

            columns = [
                "step",
                "task_id",
                "num_steps",
                "reward",
                "eval_result",
                "avg_logprob",
                "avg_entropy",
                "responses",
            ]

            # Initialize table if first call
            if self.expert_trace_table is None:
                self.expert_trace_table = wandb.Table(columns=columns)

            # Create new table with existing data (workaround for wandb table immutability)
            table = wandb.Table(columns=columns, data=self.expert_trace_table.data)

            for traj in expert_traces:
                task_id = str(traj.get("task_id", ""))
                reward = traj.get("reward", 0.0)
                eval_result = traj.get("eval_result", 0.0)

                steps = traj.get("steps", [])
                num_steps = len(steps)

                # Concatenate all responses with step markers
                responses_parts = []
                total_logprob = 0.0
                total_entropy = 0.0

                for step_data in steps:
                    step_idx = step_data.get("step_idx", 0)
                    response = step_data.get("response_text", "")
                    logprob = step_data.get("logprob", 0.0)
                    entropy = step_data.get("entropy", 0.0)

                    responses_parts.append(f"[Step {step_idx}] {response}")
                    total_logprob += logprob
                    total_entropy += entropy

                responses = "\n\n".join(responses_parts) if responses_parts else ""
                avg_logprob = total_logprob / num_steps if num_steps > 0 else 0.0
                avg_entropy = total_entropy / num_steps if num_steps > 0 else 0.0

                table.add_data(
                    step,
                    task_id,
                    num_steps,
                    reward,
                    eval_result,
                    avg_logprob,
                    avg_entropy,
                    responses,
                )

            wandb.log({"expert_hashmap_updates/trace_details_table": table}, step=step)
            self.expert_trace_table = table  # Store for accumulation
        except Exception:
            pass  # Silently skip if wandb not available

    def log_prob_histograms(self, task_prob_data: Dict[str, Dict], step: int, max_tasks: int = 10) -> None:
        """Log token probability distribution histograms for LUFFY analysis.

        Args:
            task_prob_data: Dict[task_id, Dict] where each task has:
                - "on_policy": {
                    "trace_idx": int,
                    "reward": float,
                    "steps": [{"step_idx": int, "probs": List[float]}, ...]
                  }
                - "off_policy": Optional, same structure as on_policy
            step: Training step number
            max_tasks: Maximum number of tasks to log
        """
        if self.prob_histogram_logger.backend is not None:
            self.prob_histogram_logger.log_task_histograms(task_prob_data, step, max_tasks)

    def __del__(self):
        for logger in self.loggers:
            logger.finish()
