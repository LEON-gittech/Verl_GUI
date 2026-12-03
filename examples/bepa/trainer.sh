#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# BEPA (Full: LEVEL-1 Self-Rolled Seed + LEVEL-2 Dynamic Cache) — Trainer
# ==============================================================================
# Override examples:
#   MODEL_PATH=Qwen/OpenCUA-7B AGENT_TYPE=opencua bash examples/bepa/trainer.sh
#   ROLLOUT_N=16 UPDATE_STRATEGY=shortest_step bash examples/bepa/trainer.sh
#   ENABLE_ASYNC_QUEUE=true bash examples/bepa/trainer.sh
#   STORAGE_BACKEND=azure AZURE_STORAGE_ACCOUNT=... AZURE_CONTAINER=... AZURE_SAS_TOKEN=... bash examples/bepa/trainer.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common_env.sh
source "${SCRIPT_DIR}/../common_env.sh"

EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-bepa_${AGENT_TYPE}}"
EXPERT_DATASET_PATH="${EXPERT_DATASET_PATH:-./datasets/bepa_level1_self_rolled}"
UPDATE_STRATEGY="${UPDATE_STRATEGY:-random}"  # random | shortest_step | highest_oldlogprob | lowest_entropy

python scripts/trainer_cluster_entry.py \
    env.use_new_desktop_env=true \
    env.max_steps="${MAX_STEPS}" \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.format_prompt="${SYSTEM_PROMPT}" \
    data.max_prompt_length=64000 \
    data.max_response_length=8192 \
    data.shuffle=true \
    data.expert_dataset_path="${EXPERT_DATASET_PATH}" \
    data.expert_task_ids_file="${EXPERT_TASK_IDS_FILE}" \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.optim.strategy=adamw_bf16 \
    worker.actor.max_grad_norm=1.0 \
    worker.actor.optim.lr=1e-6 \
    worker.actor.padding_free=true \
    worker.actor.ppo_epochs=1 \
    worker.actor.clip_ratio_low=0.2 \
    worker.actor.clip_ratio_high=0.3 \
    worker.actor.ulysses_sequence_parallel_size=1 \
    worker.actor.global_batch_size=16 \
    worker.actor.micro_batch_size_per_device_for_experience=4 \
    worker.actor.micro_batch_size_per_device_for_update=4 \
    worker.actor.use_stepwise_logprob=true \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.trust_remote_code=true \
    worker.actor.model.use_fused_kernels=true \
    worker.actor.model.fused_kernels_backend=triton \
    worker.actor.offload.offload_params=false \
    worker.actor.offload.offload_optimizer=false \
    worker.actor.entropy_coeff=0.001 \
    worker.rollout.agent_type="${AGENT_TYPE}" \
    worker.rollout.max_num_batched_tokens=128000 \
    worker.rollout.temperature=1.0 \
    worker.rollout.n="${ROLLOUT_N}" \
    worker.rollout.use_obs_messages_reconstruction=true \
    algorithm.disable_kl=true \
    algorithm.kl_coef=0 \
    algorithm.enable_separate_cluster=true \
    algorithm.enable_async_queue="${ENABLE_ASYNC_QUEUE}" \
    algorithm.gamma=0.95 \
    algorithm.step_grpo_weight=1.0 \
    algorithm.adv_estimator=step_grpo \
    algorithm.padding_strategy=random \
    algorithm.enable_trace_replacement=true \
    algorithm.luffy_mode=true \
    algorithm.luffy_only_all_fail=true \
    algorithm.enable_dynamic_hashmap=true \
    algorithm.dynamic_hashmap_update_strategy="${UPDATE_STRATEGY}" \
    algorithm.enable_batch_accumulation=true \
    "${STORAGE_ARGS[@]}" \
    storage.experiment_prefix="${EXPERIMENT_PREFIX}" \
    trainer.project_name="${TRAINER_PROJECT_NAME}" \
    trainer.logger="${LOGGER}" \
    trainer.n_gpus_per_node="${TRAINER_NUM_GPUS}" \
    trainer.nnodes="${TRAINER_NNODES}" \
    trainer.val_before_train=false \
    trainer.val_freq=1000 \
    trainer.total_episodes=15 \
    task_manager.poll_interval_seconds=1 \
    task_manager.debug=false \
    checkpoint.fsdp_recovery_dir="${FSDP_RECOVERY_DIR:-./checkpoints/fsdp_recovery}" \
    checkpoint.fsdp_max_keep=3 \
    checkpoint.save_optimizer_in_fsdp=true \
    checkpoint.upload_fsdp_to_azure="${UPLOAD_FSDP_TO_AZURE}"
