#!/usr/bin/env bash
# Shared helpers for hub runs. Source this file; do not execute.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${RESULTS:-$ROOT/bench/results}"
PORT="${PORT:-8100}"
BASE_URL="http://127.0.0.1:${PORT}"
SERVED_NAME="m"
LOG_DIR="$RESULTS/logs"
mkdir -p "$LOG_DIR"

gpu_total_gb() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{printf "%.2f", $1/1024}'; }

# util = budget_gb / total_gb (vLLM --gpu-memory-utilization covers weights + KV + activations)
util_for_budget() { awk -v b="$1" -v t="$(gpu_total_gb)" 'BEGIN{printf "%.3f", b/t}'; }

wait_healthy() {
  local tries=${1:-180}
  for _ in $(seq "$tries"); do
    curl -sf "$BASE_URL/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}

# start_server <tag> <vllm serve args...>; sets SERVER_PID; returns 1 if the server never became healthy
start_server() {
  local tag="$1"; shift
  # nohup: a dropped terminal websocket sends SIGHUP and would otherwise kill the server.
  nohup vllm serve "$@" --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_NAME" \
    >"$LOG_DIR/$tag.log" 2>&1 &
  SERVER_PID=$!
  wait_healthy
}

stop_server() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  # orphaned engine workers keep VRAM and make the next server die on OOM
  pkill -u "$USER" -f "VLLM::" 2>/dev/null || true
  sleep 10   # let VRAM free
}

MAXLEN="${MAXLEN:-9216}"
TOPK="${TOPK:-20}"
REF="$RESULTS/reference/reference.jsonl"
BF16=Qwen/Qwen3-30B-A3B
FP8=Qwen/Qwen3-30B-A3B-FP8

snapshot_dir() { python -c "from huggingface_hub import snapshot_download as s; print(s('$1'))"; }

eval_system() {  # <system> <budget>
  local system="$1" budget="$2"
  for split in $SPLITS; do
    for c in $CONCURRENCY; do
      python -m eval.run --run-id "${system}_b${budget}_${split}_c${c}" --system "$system" \
        --base-url "$BASE_URL" --model-name "$SERVED_NAME" --requests "$REQ_DIR/$split.jsonl" \
        --concurrency "$c" --out-dir "$RESULTS"
    done
  done
  python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --reference "$REF" --out-dir "$RESULTS/${system}_b${budget}_quality" --top-k "$TOPK" --concurrency 4
}
