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

import asyncio
import logging
import os
import time
import warnings

import ray
from omegaconf import OmegaConf

from verl.factories.rollout_factory import RolloutClusterFactory
from verl.infrastructure.docker_manager import DockerManager
from verl.trainer.config import PPOConfig
from verl.utils.py_functional import create_python_package_zip

# Import orchestrator conditionally based on configuration
from verl.task_manager.core.rollout_orchestrator import RolloutOrchestrator
import os 


def main():
    """
    Initializes the Rollout Cluster with configurable orchestrator and initialization modes.

    This script performs the following steps:
    1. Initializes a connection to the Ray cluster.
    2. Creates components either serially or in parallel based on config.initialization.parallel_enabled
    3. Starts the orchestrator's main loop for rollout coordination.

    Uses RolloutOrchestrator with service-oriented architecture for better separation of concerns.
    
    Parallel initialization utilizes orthogonal resources for 30-40% faster startup:
    - vLLM actors: GPU memory and compute
    - Environment workers: CPU cores and Docker containers  
    - Checkpoint download: Network I/O and storage bandwidth
    - Data components: CPU for tokenizer/processor loading
    """
    # Load configuration using OmegaConf to allow for CLI overrides
    cli_args = OmegaConf.from_cli()
    config = OmegaConf.structured(PPOConfig())

    if "config" in cli_args:
        file_config = OmegaConf.load(cli_args.pop("config"))
        config = OmegaConf.merge(config, file_config)

    # Pop ray_address as it is handled directly, not through the config object.
    ray_address = cli_args.pop("trainer.ray_address", cli_args.pop("ray_address", "auto"))

    config = OmegaConf.merge(config, cli_args)
    
    # Debug: Check initialization config before to_object
    if OmegaConf.select(config, "initialization") is not None:
        print(f"DEBUG: initialization config before to_object: {OmegaConf.to_container(OmegaConf.select(config, 'initialization'))}")
    else:
        print("DEBUG: No initialization config found before to_object")
    
    config = OmegaConf.to_object(config)
    
    # Debug: Check initialization config after to_object
    if hasattr(config, 'initialization'):
        print(f"DEBUG: initialization config after to_object: {config.initialization}")
    else:
        print("DEBUG: No initialization attribute after to_object")
    
    config.worker.rollout.prompt_length = config.data.max_prompt_length
    config.worker.rollout.response_length = config.data.max_response_length
    config.worker.rollout.max_steps = config.env.max_steps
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
        force=True  # Override any existing configuration
    )

    # If debug, enable DEBUG for our modules only
    if debug_flag:
        for name in (
            "verl",
            "verl.task_manager",
            "verl.task_manager.services.rollout_service",
            "verl.workers.rollout",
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
    # Some libs flip PIL loggers back to DEBUG; filter as a safeguard.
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

    # Extra guard: prevent propagation and set higher level on the specific PIL plugins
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

    # Use factory to log configuration
    factory = RolloutClusterFactory()
    factory.log_configuration(config)

    # Create the zip package
    zip_path = create_python_package_zip()

    # Initialize Ray
    if not ray.is_initialized():
        print("Initializing Ray...")
        print(f"Ray address: {ray_address}")
        ray.init(
            address=ray_address,
            runtime_env={
                "working_dir": zip_path,
                "env_vars": {
                    "TOKENIZERS_PARALLELISM": "true",
                    "NCCL_DEBUG": "WARN",
                    "NCCL_CUMEM_ENABLE": "0",  # Disable NCCL CUDA memory pool for better memory management
                    "VLLM_USE_V1": "0",  # Force V0 engine for compatibility with weight loading pattern
                    "PYTHONWARNINGS": "ignore::FutureWarning"  # Suppress pynvml and google.api_core warnings
                },
            }
        )

    # Debug: Verify Ray environment variables
    @ray.remote
    def verify_ray_environment():
        import os
        import sys
        info = {
            'RAY_TMPDIR': os.environ.get('RAY_TMPDIR', 'NOT SET'),
            'PYTHONPATH': os.environ.get('PYTHONPATH', 'NOT SET'),
            'pwd': os.getcwd(),
            'OSWorld_exists': os.path.exists(os.path.join(os.environ.get('RAY_TMPDIR', ''), 'OSWorld')),
            'desktop_env_exists': os.path.exists(os.path.join(os.environ.get('RAY_TMPDIR', ''), 'OSWorld', 'desktop_env')),
            'sys.path[0]': sys.path[0] if sys.path else 'EMPTY'
        }
        return info

    print("\n🔍 Verifying Ray Environment...")
    env_info = ray.get(verify_ray_environment.remote())
    for key, value in env_info.items():
        print(f"  {key}: {value}")
    print()

    # Clean up Docker containers using DockerManager
    docker_manager = DockerManager()
    if docker_manager.verify_docker_resources():
        docker_manager.cleanup_all_containers()

    # Check initialization configuration
    init_config = getattr(config, "initialization", None)
    parallel_init_enabled = getattr(init_config, "parallel_enabled", False) if init_config else False
    
    # Debug logging to understand configuration
    logging.info(f"Configuration detection: parallel_init_enabled={parallel_init_enabled}")
    if init_config:
        logging.info(f"Initialization config found: {init_config}")
    else:
        logging.info("No initialization config found in configuration")
    
    if parallel_init_enabled:
        # Use orchestrator with parallel initialization
        logging.info("Using orchestrator with parallel initialization for maximum startup efficiency...")
        task_manager = asyncio.run(create_orchestrator_parallel(config, factory))
    else:
        # Use orchestrator with serial initialization
        logging.info("Using orchestrator with serial initialization...")
        task_manager = create_orchestrator_serial(config, factory)

    # Check for eval_only mode
    if config.algorithm.eval_only:
        logging.info("=" * 60)
        logging.info("STANDALONE EVALUATION MODE")
        logging.info("=" * 60)
        output_dir = config.eval.output_dir or config.trainer.save_checkpoint_path
        logging.info(f"Output directory: {output_dir}")
        task_manager.run_standalone_evaluation(output_dir=output_dir)
        logging.info("Standalone evaluation completed. Exiting.")
        return

    # Start the task manager's main loop (normal training mode)
    task_manager.run()

    # The script exits after task_manager.run() completes.
    # If task_manager.run() is a blocking loop, this part might not be reached
    # until the process is terminated.
    logging.info("Rollout Cluster services are running.")


async def create_orchestrator_parallel(config, factory):
    """
    Create RolloutOrchestrator using true parallel initialization.
    
    This function uses the InitializationCoordinator to create all components
    in parallel, utilizing orthogonal resources for maximum efficiency.
    
    Args:
        config: PPO configuration
        factory: RolloutClusterFactory instance
        
    Returns:
        Initialized RolloutOrchestrator
    """
    from verl.communication.storage import Storage
    from verl.task_manager.services.initialization_coordinator import InitializationCoordinator
    
    logging.info("=== PARALLEL INITIALIZATION START ===")
    start_time = time.time()
    
    # Create resource pool (fast operation)
    resource_pool_manager = factory.create_resource_pool(config)
    
    # Create storage backend
    backend_config = {}
    if config.storage.backend == "azure":
        backend_config = (
            config.storage.azure.__dict__ 
            if hasattr(config.storage.azure, '__dict__') 
            else config.storage.azure
        )
    elif config.storage.backend == "filesystem":
        backend_config = {"path": config.storage.filesystem.path}
    
    storage = Storage(config.storage.backend, backend_config)
    
    # Create initialization coordinator
    coordinator = InitializationCoordinator(config, resource_pool_manager, storage)
    
    # Perform parallel component creation with progress monitoring
    progress_monitor_task = asyncio.create_task(
        monitor_initialization_progress(coordinator)
    )
    
    try:
        component_bundle = await coordinator.create_all_components_parallel()
    finally:
        progress_monitor_task.cancel()
    
    # Critical assertion: component bundle must not be None
    assert component_bundle is not None, (
        "CRITICAL ERROR: Component bundle is None after parallel initialization!\n"
        "This means the InitializationCoordinator failed to create components.\n"
        "Check logs above for specific component failures."
    )
    
    if component_bundle is None:
        # This should never be reached due to assertion, but kept for safety
        # Log final status for debugging
        final_status = coordinator.get_status()
        logging.error("FINAL INITIALIZATION STATUS:")
        for component, status in final_status.items():
            if isinstance(status, str):
                logging.error(f"  {component}: {status}")
            elif isinstance(status, dict):
                for key, value in status.items():
                    if value:  # Only log non-empty values
                        logging.error(f"  {component}.{key}: {value}")
        
        raise RuntimeError("Parallel component creation failed - component_bundle is None")
    
    # Verify distributed downloaders are in the bundle (for Azure backend)
    if config.storage.backend == "azure":
        if not component_bundle.distributed_downloaders:
            logging.error("WARNING: Component bundle has no distributed downloaders for Azure backend!")
            logging.error("This will prevent checkpoint downloads from working properly.")
        else:
            logging.info(f"Component bundle contains {len(component_bundle.distributed_downloaders)} distributed downloaders")
    
    # Create orchestrator from bundle with config
    orchestrator = RolloutOrchestrator(
        config=config,
        component_bundle=component_bundle
    )
    
    total_time = time.time() - start_time
    timing_summary = component_bundle.get_timing_summary()
    
    logging.info("=== PARALLEL INITIALIZATION COMPLETE ===")
    logging.info(f"Total time: {total_time:.1f}s")
    logging.info(f"Parallel efficiency: {timing_summary['parallel_efficiency']:.2%}")
    logging.info(f"Components: {component_bundle.num_vllm_workers} vLLM workers, "
                f"{component_bundle.num_env_workers} env workers")
    
    # Cleanup coordinator
    coordinator.shutdown()
    
    return orchestrator


async def monitor_initialization_progress(coordinator):
    """Monitor and log overall initialization progress."""
    try:
        while True:
            await asyncio.sleep(30.0)  # Log progress every 30 seconds
            status = coordinator.get_status()
            
            # Calculate overall progress
            components = ['vllm_actors', 'env_workers', 'checkpoint']
            completed = sum(1 for comp in components if status.get(comp) == 'ready')
            in_progress = sum(1 for comp in components if status.get(comp) == 'in_progress')
            failed = sum(1 for comp in components if status.get(comp) == 'failed')
            
            total_time = status.get('timings', {}).get('total', 0)
            
            logging.info("=" * 60)
            logging.info("🔄 INITIALIZATION PROGRESS REPORT")
            logging.info("=" * 60)
            logging.info(f"⏱️  Total elapsed time: {total_time:.0f}s")
            logging.info(f"✅ Completed: {completed}/{len(components)} components")
            logging.info(f"🔄 In progress: {in_progress} components")
            logging.info(f"❌ Failed: {failed} components")
            logging.info("")
            
            # Component-specific status
            for comp in components:
                comp_status = status.get(comp, 'unknown')
                comp_time = status.get('timings', {}).get(comp.replace('_actors', '').replace('_workers', ''), 0)
                
                if comp_status == 'ready':
                    logging.info(f"✅ {comp.replace('_', ' ').title()}: COMPLETED ({comp_time:.1f}s)")
                elif comp_status == 'in_progress':
                    logging.info(f"🔄 {comp.replace('_', ' ').title()}: IN PROGRESS ({comp_time:.1f}s so far)")
                elif comp_status == 'failed':
                    error_msg = status.get('errors', {}).get(comp.replace('_actors', '').replace('_workers', ''), 'Unknown error')
                    logging.info(f"❌ {comp.replace('_', ' ').title()}: FAILED - {error_msg}")
                else:
                    logging.info(f"⏳ {comp.replace('_', ' ').title()}: {comp_status.upper()}")
            
            logging.info("=" * 60)
            
    except asyncio.CancelledError:
        logging.info("📊 Initialization progress monitoring stopped")


def create_orchestrator_serial(config, factory):
    """
    Create RolloutOrchestrator using serial initialization (legacy).
    
    Args:
        config: PPO configuration
        factory: RolloutClusterFactory instance
        
    Returns:
        Initialized RolloutOrchestrator or RolloutTaskManager
    """
    logging.info("=== SERIAL INITIALIZATION START ===")
    
    # Create resource pool and worker group using factory
    resource_pool_manager = factory.create_resource_pool(config)
    active_rollout_wg, original_wg = factory.create_worker_group(config, resource_pool_manager)
    
    # Create data components using factory
    data_components = factory.create_data_components(config)

    # Always create RolloutOrchestrator for serial path (new architecture is default)
    logging.info("Creating RolloutOrchestrator (new architecture with serial initialization)...")
    task_manager = RolloutOrchestrator(
        config=config,
        rollout_worker_group=active_rollout_wg,
        tokenizer=data_components['tokenizer'],
        processor=data_components['processor'],
        val_dataloader=data_components['val_dataloader'],
        logger_tracker=data_components['logger'],
        original_worker_group=original_wg,
    )
    logging.info("RolloutOrchestrator initialized successfully.")
    
    logging.info("=== SERIAL INITIALIZATION COMPLETE ===")
    return task_manager




if __name__ == "__main__":
    main()
