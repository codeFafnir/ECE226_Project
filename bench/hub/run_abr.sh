#!/usr/bin/env bash
# P7 ABR systems on real SPEED-Bench. Resumable. Needs the BF16 reference from run_baselines.sh.
# Usage: REQ_DIR=... BANK_DIR=... DERIVED_DIR=... BUDGETS="16 24 32" bash bench/hub/run_abr.sh
source "$(dirname "$0")/lib_abr.sh"
source "$(dirname "$0")/serve_abr.sh"
: "${REQ_DIR:?}"; : "${BANK_DIR:?}"; : "${DERIVED_DIR:?}"
BUDGETS="${BUDGETS:-16 24 32}"
CONCURRENCY="${CONCURRENCY:-1 4 16}"
SPLITS="${SPLITS:-qualitative throughput_1k throughput_8k}"
POLICIES="${POLICIES:-abr lru_fixed hobbit static1}"
[ -s "$REF" ] || { echo "missing BF16 reference $REF: run run_baselines.sh first"; exit 1; }
cd "$ROOT"

for budget in $BUDGETS; do
  for pol in $POLICIES; do
    policy="$pol"; rung=1
    [ "$pol" = static1 ] && policy=static
    system="abr_${pol}"
    rc=0; start_abr "${system}_b${budget}" "$budget" "$policy" "$rung" || rc=$?
    if [ $rc -eq 0 ]; then
      eval_system "$system" "$budget"
    else
      echo "does_not_fit(rc=$rc)" > "$RESULTS/${system}_b${budget}.status"
    fi
    stop_server
  done
done
