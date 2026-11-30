#!/usr/bin/env bash
# Shared helpers for hub runs. Source this file; do not execute.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${RESULTS:-$ROOT/bench/results}"
PORT="${PORT:-8100}"
BASE_URL="http://127.0.0.1:${PORT}"
SERVED_NAME="m"
LOG_DIR="$HOME/hublogs/server"   # home persists across pod restarts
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
    --max-num-seqs 32 --disable-log-stats --disable-uvicorn-access-log \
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

# Pod RAM limit in GB (cgroup v2, then v1, then host MemTotal); this is what the OOM killer enforces.
pod_ram_gb() {
  local lim
  lim=$(cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null | grep -E '^[0-9]+$' | head -1 || true)
  [ -n "$lim" ] && [ "$lim" -lt $((1 << 50)) ] || lim=$(awk '/MemTotal/{print $2*1024}' /proc/meminfo)
  awk -v b="$lim" 'BEGIN{printf "%d", b/1024^3}'
}

# Host RAM kept free of pinned offload for python, vLLM API/engine processes and CUDA context.
HOST_RESERVE_GB="${HOST_RESERVE_GB:-12}"
POD_RAM_GB="$(pod_ram_gb)"
OFFLOAD_MAX_GB="${OFFLOAD_MAX_GB:-$((POD_RAM_GB - HOST_RESERVE_GB))}"
[ "$OFFLOAD_MAX_GB" -gt 0 ] || { echo "pod RAM ${POD_RAM_GB} GB leaves no room for offload"; return 1 2>/dev/null || exit 1; }
BF16_GB=61
OFFLOAD_OVERHEAD_GB=4   # KV + activations kept on GPU inside the budget

# offload_gb_for_budget <budget_gb>: BF16 weights that do not fit the GPU budget
offload_gb_for_budget() { awk -v b="$1" -v w="$BF16_GB" -v o="$OFFLOAD_OVERHEAD_GB" 'BEGIN{x=w-(b-o); printf "%d", (x>0?x:0)+1}'; }

MAXLEN="${MAXLEN:-9216}"
TOPK="${TOPK:-20}"
REF="$RESULTS/reference/reference.jsonl"
CONT="$RESULTS/reference/continuations.jsonl"
REF_SEQS_PER_PASS="${REF_SEQS_PER_PASS:-32}"   # sequences per 48-layer BF16 pass; also the resume unit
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
