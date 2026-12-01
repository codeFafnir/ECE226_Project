#!/usr/bin/env bash
# Mixed-KV helpers. Source this file; do not execute. ABR helpers live in lib_abr.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${RESULTS:-$ROOT/bench/results}"
PORT="${PORT:-8100}"
BASE_URL="http://127.0.0.1:${PORT}"
SERVED_NAME="m"
LOG_DIR="$RESULTS/logs"
KV_DIR="${KV_DIR:-$RESULTS/kv}"
DATA_DIR="${DATA_DIR:-$RESULTS/data}"
REF="$KV_DIR/reference.jsonl"
mkdir -p "$LOG_DIR" "$KV_DIR" "$DATA_DIR"

MODEL=AIDC-AI/Marco-Nano-Instruct
MAXLEN="${MAXLEN:-16384}"
TOPK="${TOPK:-20}"
SCORE_TOKENS="${SCORE_TOKENS:-128}"
N_LAYERS="${N_LAYERS:-28}"
BLOCK_SIZE=16
WINDOW=128
SINK=16
PROBE_FRAC=0.2
SEED=0
GPU_UTIL=0.90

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
  nohup vllm serve "$@" --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_NAME" \
    >"$LOG_DIR/$tag.log" 2>&1 &
  SERVER_PID=$!
  wait_healthy
}

stop_server() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  pkill -u "$USER" -f "VLLM::" 2>/dev/null || true
  sleep 10
}

# Quality server: eager, 256-token prefill chunks, prefix cache off. Caller adds --kv-cache-dtype.
serve_quality() {
  local tag="$1"; shift
  start_server "$tag" "$MODEL" --enforce-eager --max-num-batched-tokens 256 \
    --no-enable-prefix-caching --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAXLEN" --block-size "$BLOCK_SIZE" "$@"
}

# Perf server: vLLM defaults (no eager, prefix cache on), same model and cache layout.
serve_perf() {
  local tag="$1"; shift
  start_server "$tag" "$MODEL" --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAXLEN" --block-size "$BLOCK_SIZE" "$@"
}

# kvmix_env <selector> <hi_bits> <lo_bits> <hi_frac> <stats_path> <layer_control>
kvmix_env() {
  export KVMIX_SELECTOR="$1" KVMIX_HI_BITS="$2" KVMIX_LO_BITS="$3" KVMIX_HI_FRAC="$4"
  export KVMIX_WINDOW="$WINDOW" KVMIX_SINK="$SINK" KVMIX_BLOCK_SIZE="$BLOCK_SIZE"
  export KVMIX_PROBE_FRAC="$PROBE_FRAC" KVMIX_SEED="$SEED"
  export KVMIX_STATS="$5" KVMIX_LAYER_CONTROL="$6"
}

score_arm() {  # <arm>; server must already be up. Quality is concurrency 1.
  local arm="$1"
  python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --reference "$REF" --out-dir "$KV_DIR/$arm/quality" --top-k "$TOPK" --concurrency 1
  python -m eval.niah --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --niah "$DATA_DIR/niah.jsonl" --out "$KV_DIR/$arm/niah.jsonl"
}

run_perf() {  # <arm>; server must already be the perf server. Report reads perf/c1 and perf/c8.
  local arm="$1" c
  for c in 1 8; do
    python -m eval.run --run-id "c${c}" --system "$arm" --base-url "$BASE_URL" \
      --model-name "$SERVED_NAME" --requests "$DATA_DIR/perf.jsonl" \
      --concurrency "$c" --out-dir "$KV_DIR/$arm/perf"
  done
}

# eval_arm <arm>; quality server is already up (plugin env still exported).
eval_arm() {
  local arm="$1"
  score_arm "$arm" || return 1
  stop_server
  serve_perf "p_${arm}" --kv-cache-dtype auto || return 1
  run_perf "$arm" || { stop_server; return 1; }
  stop_server
}

# native_arm <arm> <kv-dtype> [extra vllm args...]
native_arm() {
  local arm="$1" dtype="$2"
  shift 2
  [ -e "$KV_DIR/$arm/DONE" ] && return 0
  mkdir -p "$KV_DIR/$arm"
  unset KVMIX_SELECTOR
  serve_quality "q_${arm}" --kv-cache-dtype "$dtype" "$@" || return 1
  score_arm "$arm" || { stop_server; return 1; }
  stop_server
  serve_perf "p_${arm}" --kv-cache-dtype "$dtype" "$@" || return 1
  run_perf "$arm" || { stop_server; return 1; }
  stop_server
  touch "$KV_DIR/$arm/DONE"
}
