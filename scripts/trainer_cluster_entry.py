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

import argparse
import logging
import os
import warnings
import ray
from omegaconf import OmegaConf

from verl.single_controller.ray import RayWorkerGroup, RayClassWithInitArgs
from verl.trainer.async_ray_trainer import AsyncRayPPOTrainer
from verl.trainer.config import PPOConfig
from verl.trainer.ray_trainer import ResourcePoolManager, Role
from verl.task_manager.train_manager import TrainerTaskManager
from verl.task_manager.sft_trainer import SFTTrainer
from verl.utils.tokenizer import get_processor, get_tokenizer
from verl.workers.async_fsdp_worker import AsyncFSDPWorkerWrapper
from verl.utils.py_functional import create_python_package_zip
from verl.utils.logging_utils import setup_logging

# Unique name for the trainer actors in the cluster
TRAINER_ACTOR_NAME = "AsyncRayPPOTrainer"
TASK_MANAGER_ACTOR_NAME = "TrainerTaskManager"


def main():
    """
    Initializes the Trainer Cluster.

    This script performs the following steps:
    1.  Initializes a connection to the Ray cluster.
    2.  Creates the `AsyncRayPPOTrainer` as a detached actor. This actor
        handles the core PPO training logic on multiple GPUs.
    3.  Creates the `TrainerTaskManager` as a detached actor. This actor
        manages data flow between the shared storage and the trainer.
    4.  Passes the actor handle of the `AsyncRayPPOTrainer` to the `TrainerTaskManager`.
    5.  Starts the `TrainerTaskManager's` main loop.
    """
    # Load configuration from file and CLI. OmegaConf handles this seamlessly.
    # setup_logging()
    cli_args = OmegaConf.from_cli()
    config = OmegaConf.structured(PPOConfig())
    
    # If a config file is specified on the command line, load it first
    if "config" in cli_args:
        file_config = OmegaConf.load(cli_args.pop("config"))
        config = OmegaConf.merge(config, file_config)

    # Merge remaining CLI arguments, which will override file settings
    config = OmegaConf.merge(config, cli_args)
    config = OmegaConf.to_object(config)
    config.deep_post_init()

    # Configure logging (controlled by task_manager.debug)
    debug_flag = False
    try:
        debug_flag = bool(getattr(getattr(config, "task_manager", None), "debug", False))
    except Exception:
        debug_flag = False

    # Keep root at INFO to avoid noisy third-party DEBUG logs
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s",
        force=True,
    )
    # If debug, enable DEBUG for our modules only
    if debug_flag:
        for name in (
            "verl",
            "verl.task_manager",
            "verl.trainer",
        ):
            logging.getLogger(name).setLevel(logging.DEBUG)

    # Silence noisy third-party loggers when in debug
    for name in (
        "PIL",
        "PIL.Image",
        "PIL.PngImagePlugin",
        "urllib3",
        "requests",
        "swanlab",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

    # Aggressively suppress asyncio warnings (especially socket.send() exceptions)
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)

    # Hard block PNG chunk debug lines like: STREAM b'IDAT' ...
    class _DropPILStream(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            try:
                msg = record.getMessage()
            except Exception:
                return True
            return (
                "STREAM b'IDAT'" not in msg
                and "STREAM b'IHDR'" not in msg
                and "STREAM b'PLTE'" not in msg
            )

    # Block Ray file system monitor warnings about disk space
    class _DropRayFileSystemWarnings(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            try:
                msg = record.getMessage()
            except Exception:
                return True
            return (
                "file_system_monitor" not in msg
                and "is over 95% full" not in msg
            )

    # Block asyncio socket warnings during shutdown
    class _DropAsyncioSocketWarnings(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            try:
                msg = record.getMessage()
            except Exception:
                return True
            return "socket.send() raised exception" not in msg

    root_logger = logging.getLogger()
    root_logger.addFilter(_DropPILStream())
    root_logger.addFilter(_DropRayFileSystemWarnings())
    root_logger.addFilter(_DropAsyncioSocketWarnings())

    pil_png = logging.getLogger("PIL.PngImagePlugin")
    pil_png.setLevel(logging.ERROR)
    pil_png.propagate = False

    # Suppress asyncio warnings at Python warnings level
    warnings.filterwarnings("ignore", category=ResourceWarning, message=".*asyncio.*")
    warnings.filterwarnings("ignore", message=".*socket.*")

    logging.getLogger(__name__).info(
        "Logging configured: debug=%s (root=INFO, verl=%s)",
        debug_flag,
        "DEBUG" if debug_flag else "INFO",
    )
    
    # Log complete configuration for debugging
    print(f"Complete Trainer Configuration:")
    print(f"  Training episodes: {config.trainer.total_episodes}")
    print(f"  Learning rate: {config.worker.actor.optim.lr}")
    print(f"  Save frequency: {config.trainer.save_freq}")
    print(f"  Validation frequency: {config.trainer.val_freq}")
    print(f"  KL penalty disabled: {config.algorithm.disable_kl}")
    print(f"  Separate cluster enabled: {config.algorithm.enable_separate_cluster}")
    
    # Log dataloader mode selection
    if config.algorithm.enable_separate_cluster:
        print(f"Separate cluster mode: using global_batch_size={config.worker.actor.global_batch_size} for dataloader")
    else:
        print(f"Traditional mode: using rollout_batch_size={config.data.rollout_batch_size} for dataloader")

    zip_path = create_python_package_zip()
    # Using "auto" allows Ray to pick up RAY_ADDRESS env var set by the launch script.
    if not ray.is_initialized():
        ray.init(
            address="auto",
            runtime_env={
                "working_dir": zip_path,   # 使用打包的zip文件
                "env_vars": {"PYTHONPATH": ".", "TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN", "PYTHONWARNINGS": "ignore::FutureWarning"},
                "eager_install": True,  # Force re-unpack on every launch (development mode)
            }
        )

    print("Ray initialized successfully for Trainer Cluster.")

    # Clean local FSDP checkpoints if requested
    if config.checkpoint.clean_local:
        print("=" * 80)
        print("CLEANING LOCAL FSDP CHECKPOINTS")
        print("=" * 80)
        print(f"Target directory: {config.checkpoint.fsdp_recovery_dir}")

        from verl.utils.checkpoint.fsdp_checkpoint_manager import cleanup_all_local_fsdp_checkpoints

        # Create a Ray remote function to execute cleanup on each training node
        @ray.remote(resources={"fsdp_cleaner": 1})
        def cleanup_node_checkpoints(fsdp_recovery_dir: str):
            return cleanup_all_local_fsdp_checkpoints(fsdp_recovery_dir)

        # Get all fsdp_cleaner resources in the cluster (one per node)
        available_resources = ray.available_resources()
        num_cleaners = int(available_resources.get("fsdp_cleaner", 0))

        if num_cleaners == 0:
            print("Warning: No fsdp_cleaner resources detected in Ray cluster, skipping cleanup")
        else:
            print(f"Launching cleanup tasks on {num_cleaners} training nodes across the cluster...")

            # Launch cleanup task on each node (one task per fsdp_cleaner resource)
            cleanup_futures = []
            for _ in range(num_cleaners):
                future = cleanup_node_checkpoints.remote(config.checkpoint.fsdp_recovery_dir)
                cleanup_futures.append(future)

            # Wait for all cleanup tasks to complete
            cleanup_results = ray.get(cleanup_futures)

            # Aggregate and report results
            total_cleaned = 0
            successful_nodes = []
            failed_nodes = []

            for result in cleanup_results:
                if result["success"]:
                    total_cleaned += result["cleaned_count"]
                    successful_nodes.append(result["node"])
                else:
                    failed_nodes.append((result["node"], result["error"]))

            print(f"Cleanup completed across {len(successful_nodes)} nodes:")
            print(f"  Total checkpoints removed: {total_cleaned}")
            if failed_nodes:
                print(f"  Failed nodes: {len(failed_nodes)}")
                for node, error in failed_nodes:
                    print(f"    - {node}: {error}")

            print("=" * 80)

    # Instantiate tokenizer and processor
    tokenizer = get_tokenizer(
        config.worker.actor.model.model_path,
        trust_remote_code=config.worker.actor.model.trust_remote_code,
    )
    processor = get_processor(
        config.worker.actor.model.model_path,
        trust_remote_code=config.worker.actor.model.trust_remote_code,
    )
    print("Tokenizer and processor loaded.")
    
    # Define worker classes and resource allocation
    # AsyncFSDPWorkerWrapper is already @ray.remote decorated, so use it directly
    role_worker_mapping = {
        Role.ActorRollout: AsyncFSDPWorkerWrapper,
        Role.Critic: AsyncFSDPWorkerWrapper,
        Role.RefPolicy: AsyncFSDPWorkerWrapper,
    }
    global_pool_id = "trainer_gpu_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }
    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    # === Phase 0: Prepare GPU for safe model initialization ===
    # Wait for GPU availability BEFORE model initialization
    from verl.utils.gpu_memory_manager import GPUMemoryManager
    
    print("=== Phase 0: Preparing GPU for safe model initialization ===")
    
    # Wait for GPU memory to become available using config parameters
    print("Waiting for GPU memory to become available...")
    temp_gpu_manager = GPUMemoryManager(
        trainer_actor=None,  # Not available yet
        poll_interval=config.task_manager.gpu_poll_interval if hasattr(config.task_manager, 'gpu_poll_interval') else 5.0,
        memory_threshold=config.task_manager.gpu_memory_threshold if hasattr(config.task_manager, 'gpu_memory_threshold') else 10.0,
        timeout=config.task_manager.gpu_management_timeout if hasattr(config.task_manager, 'gpu_management_timeout') else 300.0
    )
    
    if not temp_gpu_manager.wait_for_gpu_availability():
        print("ERROR: Failed to secure GPU availability for model initialization")
        raise RuntimeError("Cannot get GPU availability for model initialization")
    
    print("GPU memory available, proceeding with model initialization...")

    # Check training mode configuration BEFORE creating any trainer
    sft_only_mode = getattr(config.algorithm, 'sft_only_mode', False)

    if sft_only_mode:
        print("=" * 80)
        print("SFT-ONLY MODE ENABLED")
        print("=" * 80)
        print(f"SFT dataset path: {config.data.expert_dataset_path}")
        print(f"Batch size (traces): {config.data.expert_batch_size}")
        print(f"Epochs: {config.data.expert_epochs}")
        print(f"Shuffle data: {config.data.shuffle_expert}")
        print(f"Num workers: {config.data.expert_parallel_workers}")
        print("Bypassing all rollout/RL interaction - pure supervised fine-tuning")
        print("=" * 80)
        print("\nStarting SFT-only training loop...")

        # Create AsyncRayPPOTrainer for SFT-only mode (uses sft_only_mode flag)
        trainer_actor = AsyncRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
            reward_fn=None,
            val_reward_fn=None,
        )
        print("AsyncRayPPOTrainer has been initialized for SFT-only mode.")

        # Create SFTTrainer and run SFT-only training
        sft_trainer = SFTTrainer(config=config, trainer_actor=trainer_actor)
        sft_trainer.run_sft_only()
    else:
        print("Starting standard PPO training loop...")

        # Create the AsyncRayPPOTrainer as a local object (runs on entry node)
        # This ensures it can access shared cache and coordinates with TrainerTaskManager
        trainer_actor = AsyncRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=RayWorkerGroup,
            reward_fn=None,  # Reward is handled by trajectory data in async mode
            val_reward_fn=None,
        )
        print("AsyncRayPPOTrainer has been initialized as local object.")

        # Create the TrainerTaskManager as a local object (runs on entry node)
        # This ensures it has direct access to training files without Ray scheduling conflicts
        task_manager = TrainerTaskManager(
            config=config,
            trainer_actor=trainer_actor,
        )
        print(f"'{TASK_MANAGER_ACTOR_NAME}' created as local object on entry node.")

        task_manager.run()

    print("Trainer Cluster services are running.")


if __name__ == "__main__":
    main() 
