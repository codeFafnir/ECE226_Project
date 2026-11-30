#!/usr/bin/env bash
# Per-layer sensitivity (plugin, uniform INT2, one layer at a time), then the native INT4 arm that
# keeps the KEEP most sensitive layers in BF16 via --kv-cache-dtype-skip-layers.
# Prereq: run_native.sh built the reference. Usage: bash bench/hub/run_logged.sh sens bash bench/hub/run_sensitivity.sh
source "$(dirname "$0")/lib.sh"
KEEP="${KEEP:-4}"
N_DOCS="${N_DOCS:-3}"
SENS="$KV_DIR/sensitivity.json"
CONTROL="$KV_DIR/layer_control.txt"
cd "$ROOT"

if [ ! -s "$SENS" ]; then
  echo -1 >"$CONTROL"
  (
    kvmix_env uniform 2 2 1.0 "$KV_DIR/sensitivity_stats.jsonl" "$CONTROL"
    serve_quality sensitivity --kv-cache-dtype auto
    python -m eval.layer_sensitivity --base-url "$BASE_URL" --model-name "$SERVED_NAME" --reference "$REF" \
      --n-docs "$N_DOCS" --control "$CONTROL" --n-layers "$N_LAYERS" --keep "$KEEP" --top-k "$TOPK" --out "$SENS"
    stop_server
  )
fi
SKIP="$(python -c "import json; print(','.join(map(str, json.load(open('$SENS'))['keep_layers'])))")"
native_arm "native_int4_skip${KEEP}" int4_per_token_head --kv-cache-dtype-skip-layers "$SKIP"
