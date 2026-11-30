#!/usr/bin/env bash
# Plugin sweep: H0 fidelity arm, then 6 selectors x 3 average-bit budgets. Resumable per arm.
# Prereq: run_native.sh built the reference. Usage: bash bench/hub/run_logged.sh kvmix bash bench/hub/run_kvmix.sh
source "$(dirname "$0")/lib.sh"
SELECTORS="${SELECTORS:-zipcache h2o keynorm random window uniform}"
BUDGETS="${BUDGETS:-2.5:4:2 3.0:4:2 4.5:8:4}"   # target mean code bits : hi bits : lo bits
cd "$ROOT"

plugin_arm() {  # <arm> <selector> <hi_bits> <lo_bits> <hi_frac>
  local arm="$1"
  [ -e "$KV_DIR/$arm/DONE" ] && return 0
  mkdir -p "$KV_DIR/$arm"
  printf '{"selector": "%s", "hi_bits": %s, "lo_bits": %s, "hi_frac": %s}\n' "$2" "$3" "$4" "$5" >"$KV_DIR/$arm/arm.json"
  (
    kvmix_env "$2" "$3" "$4" "$5" "$KV_DIR/$arm/kvstats.jsonl" ""
    serve_quality "q_$arm" --kv-cache-dtype auto || exit 1
    eval_arm "$arm" || exit 1
    stop_server
  ) || { echo "$arm failed; see $LOG_DIR/q_$arm.log" | tee "$KV_DIR/$arm.failed"; stop_server; return 0; }
  touch "$KV_DIR/$arm/DONE"
}

# H0: must match native int4_per_token_head within its CI before any other arm means anything
plugin_arm kvmix_uniform4 uniform 4 2 1.0

for spec in $BUDGETS; do
  IFS=: read -r target hi lo <<<"$spec"
  frac="$(python -c "from kvmix.policy import hi_frac_for_budget as f; print(f($target, $hi, $lo))")"
  for sel in $SELECTORS; do
    plugin_arm "kvmix_${sel}_b${target}" "$sel" "$hi" "$lo" "$frac"
  done
done
