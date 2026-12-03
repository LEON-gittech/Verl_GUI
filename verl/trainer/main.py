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
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import json
import os
import ray
from omegaconf import OmegaConf
import logging

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..utils.py_functional import create_python_package_zip
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import CustomRewardManager
from ..infrastructure.docker_manager import DockerManager
from .config import PPOConfig
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role
from .async_ray_trainer import AsyncRayPPOTrainer

class Runner:
    """A runner for RL training. Runs locally on the entry node to access data files."""

    def run(self, config: PPOConfig):
        # print config
        config.deep_post_init()
        print(json.dumps(config.to_dict(), indent=2))

        # instantiate tokenizer
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        processor = get_processor(
            config.worker.actor.model.model_path,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )

        # define worker classes
        ray_worker_group_cls = RayWorkerGroup
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(FSDPWorker),
            Role.Critic: ray.remote(FSDPWorker),
            Role.RefPolicy: ray.remote(FSDPWorker),
        }
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        reward_fn = CustomRewardManager(tokenizer=tokenizer, config=config.worker.reward)
        val_reward_fn = CustomRewardManager(tokenizer=tokenizer, config=config.worker.reward)

        if config.algorithm.enable_separate_cluster:
            TrainerClass = AsyncRayPPOTrainer
            logging.info("Running in Asynchronous Mode.")
        else:
            TrainerClass = RayPPOTrainer
            logging.info("Running in Synchronous Mode.")
        
        trainer = TrainerClass(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        trainer.init_workers()
        trainer.fit()


def main():
    # Load configuration
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PPOConfig())

    if "config" in cli_args:
        config_path = cli_args.pop("config")
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    # Pop ray_address as it is handled directly, not through the config object.
    ray_address = cli_args.pop("trainer.ray_address", cli_args.pop("ray_address", "auto"))

    ppo_config = OmegaConf.merge(default_config, cli_args)
    ppo_config = OmegaConf.to_object(ppo_config)

    # Create the zip package for Ray runtime environment
    zip_path = create_python_package_zip()

    # Initialize Ray with runtime environment
    if not ray.is_initialized():
        print("Initializing Ray...")
        print(f"Ray address: {ray_address}")
        ray.init(
            address=ray_address,
            runtime_env={
                "working_dir": zip_path,   # Use packaged zip file
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN"
                },
            }
        )
    
    print(ray.cluster_resources().keys())

    # Clean up Docker containers using DockerManager
    docker_manager = DockerManager()
    if docker_manager.verify_docker_resources():
        print("Cleaning up Docker containers across cluster...")
        cleanup_results = docker_manager.cleanup_all_containers()
        for result in cleanup_results:
            logging.info(result)
    else:
        logging.info("No Docker resources available, skipping cleanup")

    # Create and run Runner locally on the entry node (not as Ray actor)
    # This ensures it has access to local data files
    runner = Runner()
    runner.run(ppo_config)


if __name__ == "__main__":
    main()
