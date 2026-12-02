#!/usr/bin/env bash
# zipcache 4.5 with every expert on GPU, then the same KV policy with a GPU expert slot cache.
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

REQ_DIR="${REQ_DIR:-$BIG/requests}"
SRC="$REQ_DIR/throughput_1k.jsonl"
CURATED="$REQ_DIR/throughput_1k_expert.jsonl"
OUT="$KV_DIR/expert"
mkdir -p "$OUT/zipcache_4.5" "$OUT/zipcache_4.5_abr" "$LOG_DIR"
STATS="$OUT/abr_stats.json"
# throughput_1k c1 and c3 prefill touched 232 experts in every layer.
SLOTS=64
if [ -f "$STATS" ]; then
  SLOTS="$(python -c 'import json,sys; from abrmoe.store.expert_cache import choose_slot_count; d=json.load(open(sys.argv[1])); vals=d.get("unique_max"); print(choose_slot_count(max(int(v) for v in vals)) if vals else 64)' "$STATS")"
fi

python -m eval.datasets.curate_expert --src "$SRC" --dst "$CURATED"
REF="$OUT/reference.jsonl"
HI_FRAC="$(python -c 'print((4.5-4)/(8-4))')"

run_perf_96() {
  local arm="$1"
  local c dir
  for c in 1 3; do
    dir="$OUT/$arm/perf/c${c}"
    if [ -f "$dir/perf.json" ]; then
      echo "skip $arm c$c"
      continue
    fi
    rm -rf "$dir"
    python -m eval.run --run-id "c${c}" --system "$arm" --base-url "$BASE_URL" \
      --model-name "$SERVED_NAME" --requests "$CURATED" \
      --concurrency "$c" --out-dir "$OUT/$arm/perf"
  done
}

if [ ! -e "$OUT/zipcache_4.5/DONE" ]; then
  unset ABR_EXPERT_SLOTS ABR_EXPERT_STATS
  kvmix_env zipcache 8 4 "$HI_FRAC" "$OUT/zipcache_4.5/kvstats.json" ""
  if [ "$(wc -l < "$REF" 2>/dev/null || echo 0)" -lt 96 ]; then
    serve_quality "q_zip45" --kv-cache-dtype auto || exit 1
    python -m eval.reference --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
      --requests "$CURATED" --out "$REF" --top-k "$TOPK" --concurrency 1
    stop_server
  fi
  serve_perf "p_zip45" --kv-cache-dtype auto --enforce-eager --no-enable-prefix-caching || exit 1
  run_perf_96 zipcache_4.5
  stop_server
  touch "$OUT/zipcache_4.5/DONE"
fi

if [ ! -e "$OUT/zipcache_4.5_abr/DONE" ]; then
  export ABR_EXPERT_SLOTS="$SLOTS" ABR_EXPERT_STATS="$STATS"
  kvmix_env zipcache 8 4 "$HI_FRAC" "$OUT/zipcache_4.5_abr/kvstats.json" ""
  serve_quality "q_abr" --kv-cache-dtype auto || exit 1
  python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --reference "$REF" --out-dir "$OUT/zipcache_4.5_abr/quality" --top-k "$TOPK" --concurrency 1
  stop_server
  serve_perf "p_abr" --kv-cache-dtype auto --enforce-eager --no-enable-prefix-caching || exit 1
  run_perf_96 zipcache_4.5_abr
  stop_server
  touch "$OUT/zipcache_4.5_abr/DONE"
fi

python -m eval.expert_report --curated "$CURATED" --out-dir "$OUT" \
  --stats "$STATS" --dest "$ROOT/eval/results/abr_expert_1k.json"
echo "expert 1k done"
