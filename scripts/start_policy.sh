#!/bin/bash
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${STEPORLM_PRM_DIR:-$ROOT_DIR}"
set -e

# Configuration
MODEL_PATH="${MODEL_PATH:-/path/to/ORLM-LLaMA-3-8B}"
API_PORT=8000
GPU_DEVICE="0,1,2,3"

export VLLM_USE_MULTIPROCESSING_SPAWN=1
if [ -n "${VLLM_PYTHONPATH:-}" ]; then
  export PYTHONPATH="${VLLM_PYTHONPATH}:$PYTHONPATH"
fi

# Cleanup function
API_SERVER_PID=0
cleanup() {
  [ $API_SERVER_PID -ne 0 ] && kill $API_SERVER_PID 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting vLLM server..."
> vllm_server.log

# Start vLLM server with tool-calling enabled
CUDA_VISIBLE_DEVICES=$GPU_DEVICE python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --tensor-parallel-size 4 \
  --host "0.0.0.0" \
  --port "$API_PORT" \
  --trust-remote-code \
  --max-model-len 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  > vllm_server.log 2>&1 &

API_SERVER_PID=$!

# Wait for server to start
echo "Waiting for server to start..."
for i in {1..30}; do
  curl -s http://localhost:$API_PORT/health >/dev/null && break
  [ $i -eq 30 ] && { echo "Server failed to start"; tail -20 vllm_server.log; exit 1; }
  sleep 2
done

echo "Server running on port $API_PORT. Press Ctrl+C to stop."
wait $API_SERVER_PID
