#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Baseline: Supervised Fine-Tuning (SFT) on Converted Expert Traces — Trainer
# ==============================================================================
# Pure SFT mode (no rollout cluster needed). Expects pre-tokenized step-level
# .pt files generated with `scripts/build_dataset_from_traces.py --dataset_mode sft`.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../common_env.sh
source "${SCRIPT_DIR}/../../common_env.sh"

EXPERIMENT_PREFIX="${EXPERIMENT_PREFIX:-baseline_sft}"
EXPERT_DATASET_PATH="${EXPERT_DATASET_PATH:-./datasets/converted_expert_sft}"
EXPERT_EPOCHS="${EXPERT_EPOCHS:-3}"
EXPERT_BATCH_SIZE="${EXPERT_BATCH_SIZE:-16}"
SHUFFLE_EXPERT="${SHUFFLE_EXPERT:-true}"

if [[ ! -d "${EXPERT_DATASET_PATH}" ]]; then
    echo "[ERROR] SFT dataset directory does not exist: ${EXPERT_DATASET_PATH}" >&2
    echo "        Build it first with: python scripts/build_dataset_from_traces.py --dataset_mode sft --output_dir ${EXPERT_DATASET_PATH} ..." >&2
    exit 1
fi

python scripts/trainer_cluster_entry.py \
    algorithm.sft_only_mode=true \
    data.expert_dataset_path="${EXPERT_DATASET_PATH}" \
    data.expert_epochs="${EXPERT_EPOCHS}" \
    data.expert_batch_size="${EXPERT_BATCH_SIZE}" \
    data.shuffle_expert="${SHUFFLE_EXPERT}" \
    data.pad_token_id=151643 \
    data.format_prompt="${SYSTEM_PROMPT}" \
    data.max_prompt_length=64000 \
    data.max_response_length=8192 \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.actor.optim.strategy=adamw_bf16 \
    worker.actor.max_grad_norm=1.0 \
    worker.actor.optim.lr=1e-6 \
    worker.actor.padding_free=true \
    worker.actor.ppo_epochs=1 \
    worker.actor.ulysses_sequence_parallel_size=1 \
    worker.actor.global_batch_size=16 \
    worker.actor.micro_batch_size_per_device_for_experience=4 \
    worker.actor.micro_batch_size_per_device_for_update=4 \
    worker.actor.model.model_path="${MODEL_PATH}" \
    worker.actor.model.trust_remote_code=true \
    worker.actor.model.use_fused_kernels=true \
    worker.actor.model.fused_kernels_backend=triton \
    worker.actor.offload.offload_params=false \
    worker.actor.offload.offload_optimizer=false \
    "${STORAGE_ARGS[@]}" \
    storage.experiment_prefix="${EXPERIMENT_PREFIX}" \
    trainer.project_name="${TRAINER_PROJECT_NAME}" \
    trainer.logger="${LOGGER}" \
    trainer.n_gpus_per_node="${TRAINER_NUM_GPUS}" \
    trainer.nnodes="${TRAINER_NNODES}" \
    trainer.val_before_train=false \
    trainer.val_freq=100 \
    trainer.save_freq=100 \
    trainer.total_episodes=1000 \
    task_manager.poll_interval_seconds=1 \
    task_manager.debug=false \
    checkpoint.fsdp_recovery_dir="${FSDP_RECOVERY_DIR:-./checkpoints/fsdp_recovery_sft}" \
    checkpoint.fsdp_max_keep=3 \
    checkpoint.save_optimizer_in_fsdp=true \
    checkpoint.upload_fsdp_to_azure="${UPLOAD_FSDP_TO_AZURE}"
