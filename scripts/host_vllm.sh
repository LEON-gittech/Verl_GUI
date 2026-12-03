#!/bin/bash

# Enhanced vLLM OpenAI API Server Launcher
# Based on rollout_step_grpo_uitars1.5.sh config and vllm_rollout_spmd.py enhanced initialization
# Aligned with vLLM 0.8.3 CLI syntax
#
# Usage: bash scripts/host_vllm.sh [model_path]
# Example: bash scripts/host_vllm.sh ByteDance-Seed/UI-TARS-1.5-7B

# Default model path, can be overridden by first argument or MODEL_PATH env var
model=${1:-${MODEL_PATH:-ByteDance-Seed/UI-TARS-1.5-7B}}
model_name=ui-tars

port=9000

echo "Starting vLLM server with model: $model"

# Function to clean up processes on exit
cleanup() {
    echo "Stopping all processes..."
    pkill -P $$  # Kill all child processes of this script
    exit 0
}

# Trap SIGINT (Ctrl+C) and SIGTERM to run cleanup function
trap cleanup SIGINT SIGTERM

export VLLM_USE_V1=0
echo VLLM_USE_V1

# Start processes with enhanced vLLM configuration
for i in {0..3}; do
    CUDA_VISIBLE_DEVICES=$i python -m vllm.entrypoints.openai.api_server \
        --served-model-name $model_name \
        --model $model \
        --port $((9000 + i)) \
        \
        `# === Core Engine Configuration ===` \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.9 \
        --trust-remote-code \
        --dtype bfloat16 \
        \
        `# === Context and Batching ===` \
        --max-model-len 5000 \
        --max-num-seqs 16 \
        --max-num-batched-tokens 32768 \
        \
        `# === VLM Configuration ===` \
        --limit-mm-per-prompt image=1 \
        \
        `# === Performance Optimization ===` \
        --enable-prefix-caching \
        --load-format auto \
        --disable-log-stats \
        \
        `# === Random Seed ===` \
        --seed 42 &
done

# Wait to keep the script running
wait
