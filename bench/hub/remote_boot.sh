#!/usr/bin/env bash
# On the g6 box, after bench/hub/launch_l4.sh has cloned branch raghu. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/../.."
source bench/hub/env.sh
STAMP="$BIG/status"
REQ_DIR="$BIG/requests"
mkdir -p "$STAMP" "$REQ_DIR"
exec > >(tee -a "$BIG/remote_boot.log") 2>&1
echo "== remote_boot $(date) branch=$(git rev-parse --abbrev-ref HEAD) sha=$(git rev-parse --short HEAD) =="
[ "$(git rev-parse --abbrev-ref HEAD)" = "raghu" ] || { echo "expected branch raghu" >&2; exit 1; }

if ! "$BIG/venvs/kv/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
  rm -rf "$BIG/venvs/kv"
  bash bench/hub/setup.sh "$BIG/venvs/kv"
fi
# shellcheck disable=SC1091
source "$BIG/venvs/kv/bin/activate"
source bench/hub/lib.sh

if [ ! -e "$STAMP/model.ok" ]; then
  bash bench/hub/download.sh "$MODEL"
  touch "$STAMP/model.ok"
fi
if [ ! -e "$STAMP/data.ok" ]; then
  bash bench/hub/prepare_speedbench.sh
  touch "$STAMP/data.ok"
fi
if [ ! -e "$STAMP/tokenize.ok" ]; then
  for cfg in qualitative throughput_1k throughput_8k; do
    if [ "$cfg" = qualitative ]; then n=880; else n=1536; fi
    python -m eval.datasets.prepare_requests --data-dir "$BIG/speedbench" --config "$cfg" \
      --max-examples "$n" --seed 0 --tokenizer "$MODEL" --out "$REQ_DIR/$cfg.jsonl"
  done
  touch "$STAMP/tokenize.ok"
fi
if [ ! -e "$STAMP/smoke.ok" ]; then
  REQ_DIR="$REQ_DIR" OUT_ROOT="$KV_DIR/speed_smoke" MAX_EXAMPLES=20 SPLITS=qualitative \
    BUDGETS="3.0:4:2" bash bench/hub/run_speed_kv.sh
  test -s "$KV_DIR/speed_smoke/qualitative/reference.jsonl"
  test -s "$KV_DIR/speed_smoke/qualitative/zipcache_b3.0/quality/quality.json"
  test -s "$KV_DIR/speed_smoke/qualitative/zipcache_b3.0/perf/c1/perf.json"
  touch "$STAMP/smoke.ok"
fi
if [ ! -e "$STAMP/full.ok" ]; then
  SPLITS=throughput_1k BUDGETS="4.5:8:4" PERF_C="1 3" \
    REQ_DIR="$REQ_DIR" OUT_ROOT="$KV_DIR/speed" bash bench/hub/run_speed_kv.sh
  touch "$STAMP/full.ok"
fi
echo "SPEED_KV_DONE $(date)"
