#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# BEPA LEVEL-1: Plan-Conditioned Self-Rolling Trajectory Collection
# ==============================================================================
# Launches local vLLM OpenAI-compatible servers via `scripts/host_vllm.sh`
# (or connects to an existing server when START_VLLM=false) and runs
# `OSWorld/run_multienv_uitars15_v1.py` with plan-conditioned retry enabled
# (`--enable_retry --plan_dir ...`) to collect self-rolled trajectories.
#
# Usage:
#   PLAN_DIR=/path/to/plans bash examples/eval/collect_level1_self_roll.sh [model_path]
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common_env.sh
source "${SCRIPT_DIR}/../common_env.sh"

MODEL_PATH="${1:-${MODEL_PATH}}"
PLAN_DIR="${PLAN_DIR:-${REPO_ROOT}/plans}"
RESULT_DIR="${RESULT_DIR:-${REPO_ROOT}/results_level1_self_roll}"
TEST_META_PATH="${TEST_META_PATH:-evaluation_examples/test_all.json}"
NUM_COLLECT_ENVS="${NUM_COLLECT_ENVS:-16}"
VLLM_WORKERS="${VLLM_WORKERS:-4}"
SERVER_IP="${SERVER_IP:-http://127.0.0.1}"
SERVER_PORT="${SERVER_PORT:-9000}"
START_VLLM="${START_VLLM:-true}"
RETRY_THRESHOLD="${RETRY_THRESHOLD:-0.5}"

if [[ ! -d "${PLAN_DIR}" ]]; then
    echo "[ERROR] Plan directory not found: ${PLAN_DIR}" >&2
    echo "        Extract plans first (e.g., into <PLAN_DIR>/<domain>/<task_id>.txt) and set PLAN_DIR." >&2
    exit 1
fi

VLLM_PID=""
cleanup() {
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "Stopping background vLLM server (PID=${VLLM_PID})..."
        kill "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ "${START_VLLM}" == "true" ]]; then
    echo "Starting vLLM server via scripts/host_vllm.sh for model: ${MODEL_PATH}"
    bash "${REPO_ROOT}/scripts/host_vllm.sh" "${MODEL_PATH}" &
    VLLM_PID=$!

    echo "Waiting for vLLM server at ${SERVER_IP}:${SERVER_PORT}/v1/models ..."
    for _ in $(seq 1 120); do
        if curl -sf "${SERVER_IP}:${SERVER_PORT}/v1/models" >/dev/null 2>&1; then
            echo "vLLM server is ready."
            break
        fi
        sleep 5
    done
    if ! curl -sf "${SERVER_IP}:${SERVER_PORT}/v1/models" >/dev/null 2>&1; then
        echo "[ERROR] Timed out waiting for vLLM server at ${SERVER_IP}:${SERVER_PORT}" >&2
        exit 1
    fi
fi

mkdir -p "${RESULT_DIR}"
cd "${REPO_ROOT}/OSWorld"
mkdir -p logs

python run_multienv_uitars15_v1.py \
    --headless \
    --provider_name docker \
    --model "${SERVED_MODEL_NAME:-ui-tars}" \
    --server_ip "${SERVER_IP}" \
    --server_port "${SERVER_PORT}" \
    --vllm_workers "${VLLM_WORKERS}" \
    --num_envs "${NUM_COLLECT_ENVS}" \
    --max_steps "${MAX_STEPS}" \
    --temperature 1.0 \
    --test_all_meta_path "${TEST_META_PATH}" \
    --result_dir "${RESULT_DIR}" \
    --enable_retry \
    --retry_threshold "${RETRY_THRESHOLD}" \
    --plan_dir "${PLAN_DIR}"

echo "LEVEL-1 self-rolling complete. Trajectories saved to: ${RESULT_DIR}"
