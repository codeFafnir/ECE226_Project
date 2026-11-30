#!/usr/bin/env bash
# P6 gates on the hub.
#  1. static rung 3 (everything resident) must match the BF16 reference closely through vLLM.
#  2. ABR policy soak under a tight budget: server stays healthy, residency invariants hold.
# Usage: REQ_DIR=... BANK_DIR=... DERIVED_DIR=... bash bench/hub/p6_gate.sh
source "$(dirname "$0")/lib_abr.sh"
source "$(dirname "$0")/serve_abr.sh"
: "${REQ_DIR:?}"; : "${BANK_DIR:?}"; : "${DERIVED_DIR:?}"
[ -s "$REF" ] || { echo "missing BF16 reference $REF: run run_baselines.sh first"; exit 1; }
cd "$ROOT"
GATE_BUDGET="${GATE_BUDGET:-38}"
SOAK_BUDGET="${SOAK_BUDGET:-16}"
OUT="$RESULTS/p6_gate"; mkdir -p "$OUT"

start_abr gate_static3 "$GATE_BUDGET" static 3 || { echo "P6 GATE 1 FAIL: server did not start (see $LOG_DIR/gate_static3.log)"; exit 1; }
python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" --reference "$REF" \
  --out-dir "$OUT/static3_quality" --top-k "$TOPK" --concurrency 4
stop_server
python - <<PY
import json, sys
o = json.load(open("$OUT/static3_quality/quality.json"))["overall"]
print(o)
ok = o["mean_top1_agreement"] >= 0.85 and abs(o["mean_delta_nll"]) <= 0.10
print("P6 GATE 1 (parity)", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

start_abr gate_soak "$SOAK_BUDGET" abr 1 || { echo "P6 GATE 2 FAIL: server did not start"; exit 1; }
timeout 900 python -m eval.run --run-id "gate_soak_c16" --system abr_abr --base-url "$BASE_URL" \
  --model-name "$SERVED_NAME" --requests "$REQ_DIR/qualitative.jsonl" --concurrency 16 --out-dir "$OUT" || true
curl -sf "$BASE_URL/health" >/dev/null && alive=1 || alive=0
stop_server
python - <<PY
import json, sys
s = json.load(open("$RESULTS/abr_stats/gate_soak.json"))
total = sum(s["rung_histogram"].values())
print(s)
ok = $alive == 1 and total == 48 * 128 and s["step"] > 0 and s["fetches"] > 0
print("P6 GATE 2 (soak)", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
