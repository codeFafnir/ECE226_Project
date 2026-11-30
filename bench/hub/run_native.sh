#!/usr/bin/env bash
# Native vLLM KV dtypes as baselines: BF16 reference, then quality + NIAH + perf per dtype. Resumable.
# Prereq: gate_kv.sh ran. Usage: NATIVE="auto int8_per_token_head ..." bash bench/hub/run_logged.sh native bash bench/hub/run_native.sh
source "$(dirname "$0")/lib.sh"
NATIVE="${NATIVE:-auto int8_per_token_head int4_per_token_head turboquant_4bit_nc turboquant_3bit_nc}"
cd "$ROOT"

if [ ! -s "$REF" ]; then
  serve_quality ref_bf16 --kv-cache-dtype auto
  python -m eval.longref --base-url "$BASE_URL" --model-name "$SERVED_NAME" --requests "$DATA_DIR/docs.jsonl" \
    --out "$REF" --score-tokens "$SCORE_TOKENS" --top-k "$TOPK"
  stop_server
fi

for dtype in $NATIVE; do
  native_arm "native_$dtype" "$dtype" || { echo "native_$dtype failed; see $LOG_DIR" | tee "$KV_DIR/native_$dtype.failed"; stop_server; }
done
