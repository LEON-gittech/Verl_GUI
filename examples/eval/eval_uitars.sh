#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Standalone Evaluation: UI-TARS Agent on OSWorld-Verified
# ==============================================================================
# Usage:
#   bash examples/eval/eval_uitars.sh <checkpoint_or_hf_model_path>
# Example:
#   bash examples/eval/eval_uitars.sh LEONW24/BEPA-7B-S2
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common_env.sh
source "${SCRIPT_DIR}/../common_env.sh"

CHECKPOINT_PATH="${1:-${MODEL_PATH}}"
MODEL_NAME="$(basename "${CHECKPOINT_PATH}")"
OUTPUT_DIR="${OUTPUT_DIR:-./eval_results/uitars_${MODEL_NAME}}"
VAL_FILES="${VAL_FILES:-OSWorld/evaluation_examples/test_all.json}"
ROLLOUT_N="${ROLLOUT_N:-3}"

echo "Evaluating UI-TARS checkpoint: ${CHECKPOINT_PATH}"
echo "Validation split: ${VAL_FILES} | Rollout seeds (n): ${ROLLOUT_N}"
echo "Output directory: ${OUTPUT_DIR}"

python scripts/rollout_cluster_entry.py \
    algorithm.eval_only=true \
    algorithm.enable_separate_cluster=true \
    worker.rollout.agent_type=uitars \
    data.val_files="${VAL_FILES}" \
    data.format_prompt="${SYSTEM_PROMPT}" \
    eval.output_dir="${OUTPUT_DIR}" \
    trainer.n_gpus_per_node="${ROLLOUT_NUM_GPUS}" \
    trainer.nnodes="${ROLLOUT_NNODES}" \
    env.num_envs="${NUM_ENVS}" \
    env.use_new_desktop_env=true \
    env.max_steps="${MAX_STEPS}" \
    worker.actor.model.model_path="${CHECKPOINT_PATH}" \
    worker.actor.padding_free=true \
    worker.actor.use_stepwise_logprob=true \
    worker.actor.micro_batch_size_per_device_for_experience=16 \
    worker.actor.model.trust_remote_code=true \
    worker.actor.fsdp.torch_dtype=bf16 \
    data.max_prompt_length=8192 \
    data.max_response_length=300 \
    data.max_pixels=2116800 \
    data.min_pixels=256 \
    worker.rollout.enable_dynamic_padding=true \
    worker.rollout.gpu_memory_utilization=0.95 \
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
    "${STORAGE_ARGS[@]}" \
    storage.experiment_prefix="eval_uitars_${MODEL_NAME}" \
    trainer.project_name="${ROLLOUT_PROJECT_NAME}" \
    trainer.logger="${LOGGER}" \
    task_manager.poll_interval_seconds=1 \
    performance_monitoring.enabled=false \
    task_manager.debug=false \
    initialization.parallel_enabled=true \
    initialization.timeout_seconds=300 \
    initialization.vllm_verification_enabled=true

echo "Evaluation completed. Results saved to: ${OUTPUT_DIR}"
