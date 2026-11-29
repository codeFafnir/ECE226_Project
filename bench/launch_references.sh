#!/usr/bin/env bash
# Standalone reference launchers for RTX 6000 Ada pod (Phase 1).
set -euo pipefail

MODEL_FP8="${MODEL_FP8:-Qwen/Qwen3-30B-A3B-FP8}"
MODEL_BF16="${MODEL_BF16:-Qwen/Qwen3-30B-A3B}"
PORT_R1="${PORT_R1:-8001}"
PORT_R2="${PORT_R2:-8002}"

cmd="${1:-help}"

case "$cmd" in
  r1)
    # R1: vLLM FP8 fully resident — speed/quality upper bound
    exec vllm serve "$MODEL_FP8" --port "$PORT_R1" --dtype auto --max-model-len 32768
    ;;
  r2)
    # R2: BF16 quality reference via CPU offload
    exec vllm serve "$MODEL_BF16" --port "$PORT_R2" --dtype bfloat16 --cpu-offload-gb 40 --max-model-len 8192
    ;;
  r3)
    # R3: llama.cpp Q4_K_M with MoE CPU experts
    GGUF="${GGUF:?set GGUF path}"
    exec llama-server -m "$GGUF" --port 8003 -ngl 99 --n-cpu-moe 48
    ;;
  smoke)
    curl -s "http://127.0.0.1:${PORT_R1}/v1/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"r1","prompt":"hello","max_tokens":8,"temperature":0}' | head -c 400
    echo
    ;;
  help|*)
    echo "usage: $0 {r1|r2|r3|smoke}"
    exit 1
    ;;
esac
