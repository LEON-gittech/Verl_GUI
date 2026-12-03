#!/usr/bin/env bash
# ==============================================================================
# Shared Environment & Storage Configuration for BEPA / Verl-GUI Launch Recipes
# ==============================================================================
# Sourced by trainer.sh, rollout.sh, and eval/*.sh scripts.
# All variables can be overridden via environment variables before launching.
# ==============================================================================

COMMON_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${COMMON_ENV_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# ------------------------------------------------------------------------------
# Model & Agent Configuration
# ------------------------------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-ByteDance-Seed/UI-TARS-1.5-7B}"
AGENT_TYPE="${AGENT_TYPE:-uitars}"  # Supported: uitars | opencua
SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are a helpful assistant.}"

# ------------------------------------------------------------------------------
# Dataset & Task Splits
# ------------------------------------------------------------------------------
TRAIN_FILES="${TRAIN_FILES:-OSWorld/evaluation_examples/test_all.json}"
VAL_FILES="${VAL_FILES:-OSWorld/evaluation_examples/test_all.json}"
EXPERT_TASK_IDS_FILE="${EXPERT_TASK_IDS_FILE:-data/task_splits/self_rolled_new_task.txt}"

# ------------------------------------------------------------------------------
# Cluster & Rollout Defaults
# ------------------------------------------------------------------------------
TRAINER_NUM_GPUS="${TRAINER_NUM_GPUS:-8}"
TRAINER_NNODES="${TRAINER_NNODES:-2}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-4}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-2}"
NUM_ENVS="${NUM_ENVS:-128}"
ROLLOUT_N="${ROLLOUT_N:-8}"
MAX_STEPS="${MAX_STEPS:-15}"
ENABLE_ASYNC_QUEUE="${ENABLE_ASYNC_QUEUE:-false}"

# ------------------------------------------------------------------------------
# Logging Configuration
# ------------------------------------------------------------------------------
# Default enables console + wandb; set LOGGER="[console]" if running offline.
TRAINER_PROJECT_NAME="${TRAINER_PROJECT_NAME:-verl_gui_bepa}"
ROLLOUT_PROJECT_NAME="${ROLLOUT_PROJECT_NAME:-verl_gui_rollout}"
LOGGER="${LOGGER:-[console,wandb]}"

if [[ "${LOGGER}" == *"wandb"* ]] && [[ -z "${WANDB_API_KEY:-}" ]]; then
    echo "[WARN] LOGGER=${LOGGER} includes wandb, but WANDB_API_KEY is not set."
    echo "       Export WANDB_API_KEY or set LOGGER=[console] to disable Weights & Biases."
fi

# ------------------------------------------------------------------------------
# Storage Backend Configuration (default: filesystem; optional: azure)
# ------------------------------------------------------------------------------
STORAGE_BACKEND="${STORAGE_BACKEND:-filesystem}"
STORAGE_PATH="${STORAGE_PATH:-${REPO_ROOT}/shared_storage}"
AZURE_TEMP_DIR="${AZURE_TEMP_DIR:-/tmp/azure_checkpoints}"

STORAGE_ARGS=()
UPLOAD_FSDP_TO_AZURE="false"

setup_storage_args() {
    case "${STORAGE_BACKEND}" in
        filesystem)
            mkdir -p "${STORAGE_PATH}"
            STORAGE_ARGS=(
                "storage.backend=filesystem"
                "storage.filesystem.path=${STORAGE_PATH}"
            )
            UPLOAD_FSDP_TO_AZURE="false"
            ;;
        azure)
            local missing=()
            [[ -z "${AZURE_STORAGE_ACCOUNT:-}" ]] && missing+=("AZURE_STORAGE_ACCOUNT")
            [[ -z "${AZURE_CONTAINER:-}" ]] && missing+=("AZURE_CONTAINER")
            [[ -z "${AZURE_SAS_TOKEN:-}" ]] && missing+=("AZURE_SAS_TOKEN")
            if [[ ${#missing[@]} -gt 0 ]]; then
                echo "[ERROR] STORAGE_BACKEND=azure requires: ${missing[*]}" >&2
                echo "        Please export AZURE_STORAGE_ACCOUNT, AZURE_CONTAINER, and AZURE_SAS_TOKEN." >&2
                exit 1
            fi
            mkdir -p "${AZURE_TEMP_DIR}"
            export AZCOPY_CONCURRENCY_VALUE="${AZCOPY_CONCURRENCY_VALUE:-1000}"
            export AZCOPY_BUFFER_GB="${AZCOPY_BUFFER_GB:-8}"
            export AZCOPY_CAP_MBPS="${AZCOPY_CAP_MBPS:-0}"
            export AZCOPY_SHOW_PERF_STATES="${AZCOPY_SHOW_PERF_STATES:-false}"
            STORAGE_ARGS=(
                "storage.backend=azure"
                "storage.azure.storage_account=${AZURE_STORAGE_ACCOUNT}"
                "storage.azure.container=${AZURE_CONTAINER}"
                "storage.azure.sas_token=${AZURE_SAS_TOKEN}"
                "storage.azure.temp_dir=${AZURE_TEMP_DIR}"
            )
            UPLOAD_FSDP_TO_AZURE="${UPLOAD_FSDP_TO_AZURE_OVERRIDE:-true}"
            ;;
        *)
            echo "[ERROR] Unsupported STORAGE_BACKEND='${STORAGE_BACKEND}'. Must be 'filesystem' or 'azure'." >&2
            exit 1
            ;;
    esac
}

setup_storage_args
