#!/bin/bash
# vLLM v1 Server Launcher (vLLM 0.8.3)
# Usage: bash scripts/host_vllm_v1.sh [model_path]

model=${1:-${MODEL_PATH:-ByteDance-Seed/UI-TARS-1.5-7B}}
model_name=ui-tars
port=9000

cleanup() { pkill -P $$; exit 0; }
trap cleanup SIGINT SIGTERM

export VLLM_USE_V1=1

echo "Starting vLLM v1 server with model: $model"

for i in {0..3}; do
    CUDA_VISIBLE_DEVICES=$i vllm serve $model \
        --served-model-name $model_name \
        --port $((port + i)) \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.9 \
        --trust-remote-code \
        --dtype bfloat16 \
        --seed 42 &
done

wait
