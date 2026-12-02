#!/usr/bin/env bash
# Native KV plus the expert cache, with CUDA graphs. Zipcache stays on the eager server.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f /data/abr/venvs/kv/bin/activate ]; then
  # shellcheck disable=SC1091
  source /data/abr/venvs/kv/bin/activate
fi
source bench/hub/env.sh
if [ -d /data/hf/hub/models--AIDC-AI--Marco-Nano-Instruct ]; then
  export HF_HOME=/data/hf
fi
source bench/hub/lib.sh

unset KVMIX_SELECTOR KVMIX_HI_BITS KVMIX_LO_BITS KVMIX_HI_FRAC KVMIX_STATS KVMIX_LAYER_CONTROL
REQ_DIR="${REQ_DIR:-$BIG/requests}"
CURATED="$REQ_DIR/throughput_1k_expert.jsonl"
EAGER_STATS="$KV_DIR/expert/abr_stats.json"
OUT="$KV_DIR/expert_graph"
mkdir -p "$OUT" "$LOG_DIR"
STATS="$OUT/abr_stats.json"
# Same measurement as run_expert_1k.sh: prefill unique count is 232, above 32.
SLOTS=64
if [ -f "$EAGER_STATS" ]; then
  SLOTS="$(python -c 'import json,sys; from abrmoe.store.expert_cache import choose_slot_count; d=json.load(open(sys.argv[1])); vals=d.get("unique_max"); print(choose_slot_count(max(int(v) for v in vals)) if vals else 64)' "$EAGER_STATS")"
fi
export ABR_EXPERT_SLOTS="$SLOTS" ABR_EXPERT_STATS="$STATS"
python -m eval.datasets.curate_expert --src "$REQ_DIR/throughput_1k.jsonl" --dst "$CURATED"

if [ ! -e "$OUT/DONE" ]; then
  serve_perf "p_graph" --kv-cache-dtype auto --no-enable-prefix-caching --max-num-seqs 4 --max-cudagraph-capture-size 4 || {
    echo "graph server failed to start"
    exit 1
  }
  if ! grep -qi "capturing cuda graph" "$LOG_DIR/p_graph.log"; then
    echo "CUDA graph capture did not start; see $LOG_DIR/p_graph.log"
    exit 1
  fi
  for c in 1 3; do
    dir="$OUT/perf/c${c}"
    if [ -f "$dir/perf.json" ]; then
      echo "skip graph c$c"
      continue
    fi
    rm -rf "$dir"
    python -m eval.run --run-id "c${c}" --system graph_abr --base-url "$BASE_URL" \
      --model-name "$SERVED_NAME" --requests "$CURATED" \
      --concurrency "$c" --out-dir "$OUT/perf"
  done
  stop_server
  touch "$OUT/DONE"
fi
echo "expert graph done slots=$SLOTS"
