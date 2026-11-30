#!/usr/bin/env bash
# Shared helpers for the mixed-KV hub runs (Marco-Nano on vLLM). Source this file; do not execute.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULTS="${RESULTS:-$ROOT/bench/results}"
KV_DIR="$RESULTS/kv"
DATA_DIR="${DATA_DIR:-$KV_DIR/data}"
PORT="${PORT:-8100}"
BASE_URL="http://127.0.0.1:${PORT}"
SERVED_NAME="m"
LOG_DIR="$HOME/hublogs/server"   # home persists across pod restarts
mkdir -p "$LOG_DIR" "$KV_DIR"

MODEL=AIDC-AI/Marco-Nano-Instruct
N_LAYERS=28
MAXLEN="${MAXLEN:-17408}"            # 16k documents + generation headroom
SCORE_TOKENS="${SCORE_TOKENS:-2000}" # teacher-forced tail of every document
TOPK="${TOPK:-20}"
CHUNK="${CHUNK:-256}"                # prefill chunk: earlier chunks are already quantized when later ones are scored
UTIL="${UTIL:-0.85}"
ATTN_BACKEND="${ATTN_BACKEND:-TRITON_ATTN}"  # the backend that implements int4/int8_per_token_head
REF="$KV_DIR/reference.jsonl"
KVMIX_WINDOW="${KVMIX_WINDOW:-128}"
KVMIX_SINK="${KVMIX_SINK:-16}"

wait_healthy() {
  local tries=${1:-180}
  for _ in $(seq "$tries"); do
    curl -sf "$BASE_URL/health" >/dev/null 2>&1 && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}

# start_server <tag> <extra vllm args...>; sets SERVER_PID; returns 1 if the server never became healthy
start_server() {
  local tag="$1"; shift
  # nohup: a dropped terminal websocket sends SIGHUP and would otherwise kill the server.
  nohup vllm serve "$MODEL" --dtype bfloat16 --max-model-len "$MAXLEN" --gpu-memory-utilization "$UTIL" \
    --attention-backend "$ATTN_BACKEND" --host 127.0.0.1 --port "$PORT" --served-model-name "$SERVED_NAME" \
    --max-num-seqs 8 --disable-log-stats --disable-uvicorn-access-log "$@" \
    >"$LOG_DIR/$tag.log" 2>&1 &
  SERVER_PID=$!
  wait_healthy
}

stop_server() {
  kill "${SERVER_PID:-}" 2>/dev/null || true
  wait "${SERVER_PID:-}" 2>/dev/null || true
  pkill -u "$USER" -f "vllm serve" 2>/dev/null || true   # server started in a subshell
  # orphaned engine workers keep VRAM and make the next server die on OOM
  pkill -u "$USER" -f "VLLM::" 2>/dev/null || true
  sleep 10   # let VRAM free
}

# Quality servers: eager + small prefill chunks + no prefix cache, so every arm (and the BF16
# reference) sees the same chunked schedule and the plugin can mutate cache blocks in place.
serve_quality() {  # <tag> <extra vllm args...>
  local tag="$1"; shift
  start_server "$tag" --enforce-eager --no-enable-prefix-caching --max-num-batched-tokens "$CHUNK" "$@"
}

# kvmix_env <selector> <hi_bits> <lo_bits> <hi_frac> <stats file> <layer control file or empty>
kvmix_env() {
  export KVMIX_SELECTOR="$1" KVMIX_HI_BITS="$2" KVMIX_LO_BITS="$3" KVMIX_HI_FRAC="$4"
  export KVMIX_STATS="$5" KVMIX_LAYER_CONTROL="$6"
  export KVMIX_WINDOW KVMIX_SINK KVMIX_BLOCK_SIZE=16 KVMIX_PROBE_FRAC=0.1 KVMIX_SEED=0
  mkdir -p "$(dirname "$5")"
  rm -f "$5"
}

# eval_arm <arm>: teacher-forced quality on the documents plus NIAH accuracy against the running server
eval_arm() {
  local arm="$1" out="$KV_DIR/$1"
  mkdir -p "$out"
  python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --reference "$REF" --out-dir "$out/quality" --top-k "$TOPK" --concurrency 1
  python -m eval.niah --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --niah "$DATA_DIR/niah.jsonl" --out "$out/niah.jsonl"
}

# native_arm <arm> <kv-cache-dtype> <extra vllm args...>: quality on the quality server, perf on a default server
native_arm() {
  local arm="$1" dtype="$2"; shift 2
  [ -e "$KV_DIR/$arm/DONE" ] && return 0
  mkdir -p "$KV_DIR/$arm"
  # explicit || return: callers use `native_arm ... || handler`, which disables set -e inside
  serve_quality "q_$arm" --kv-cache-dtype "$dtype" "$@" || return 1
  eval_arm "$arm" || return 1
  stop_server
  start_server "p_$arm" --kv-cache-dtype "$dtype" "$@" || return 1
  grep -h "KV cache size" "$LOG_DIR/p_$arm.log" >"$KV_DIR/$arm/kv_capacity.txt" || echo "no capacity line in log" >"$KV_DIR/$arm/kv_capacity.txt"
  for c in 1 8; do
    python -m eval.run --run-id "c$c" --system "$arm" --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
      --requests "$DATA_DIR/perf.jsonl" --concurrency "$c" --out-dir "$KV_DIR/$arm/perf" || return 1
  done
  stop_server
  touch "$KV_DIR/$arm/DONE"
}
