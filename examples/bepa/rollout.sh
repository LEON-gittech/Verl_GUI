#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# BEPA (Full: LEVEL-1 Self-Rolled Seed + LEVEL-2 Dynamic Cache) — Rollout
# ==============================================================================
# Make sure EXPERIMENT_PREFIX, ROLLOUT_N, AGENT_TYPE, and ENABLE_ASYNC_QUEUE
# match the corresponding trainer.sh invocation.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common_env.sh
source "${SCRIPT_DIR}/../common_env.sh"

EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-bepa_${AGENT_TYPE}}"

python scripts/rollout_cluster_entry.py \
    trainer.n_gpus_per_node="${ROLLOUT_NUM_GPUS}" \
    trainer.nnodes="${ROLLOUT_NNODES}" \
    env.num_envs="${NUM_ENVS}" \
    env.use_new_desktop_env=true \
    env.max_steps="${MAX_STEPS}" \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.format_prompt="${SYSTEM_PROMPT}" \
    data.max_prompt_length=8192 \
    data.max_response_length=300 \
    data.max_pixels=2116800 \
    data.min_pixels=256 \
    algorithm.enable_separate_cluster=true \
    algorithm.enable_async_queue="${ENABLE_ASYNC_QUEUE}" \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.trust_remote_code=true \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.padding_free=true \
    worker.actor.use_stepwise_logprob=true \
    worker.actor.micro_batch_size_per_device_for_experience=16 \
    worker.rollout.agent_type="${AGENT_TYPE}" \
    worker.rollout.enable_dynamic_padding=true \
    worker.rollout.gpu_memory_utilization=0.9 \
    worker.rollout.temperature=1.0 \
    worker.rollout.limit_images=1 \
    worker.rollout.max_history_images=1 \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.n="${ROLLOUT_N}" \
    worker.rollout.max_num_batched_tokens=32768 \
    worker.rollout.max_num_seqs=16 \
    worker.rollout.enable_vllm_offload=false \
    worker.rollout.use_enhanced_vllm_init=true \
    worker.rollout.enable_prefix_caching=true \
    worker.rollout.load_format=auto \
    worker.rollout.repetition_penalty=1.0 \
    worker.rollout.seed=42 \
    worker.rollout.use_obs_messages_reconstruction=true \
    "${STORAGE_ARGS[@]}" \
    storage.experiment_prefix="${EXPERIMENT_PREFIX}" \
    trainer.project_name="${ROLLOUT_PROJECT_NAME}" \
    trainer.logger="${LOGGER}" \
    task_manager.poll_interval_seconds=1 \
    task_manager.debug=false \
    performance_monitoring.enabled=false \
    initialization.parallel_enabled=true \
    initialization.timeout_seconds=300 \
    initialization.vllm_verification_enabled=true
