#!/usr/bin/env bash
# P7: full matrix. Order matters: baselines create the BF16 reference that every system is scored against.
# Usage: REQ_DIR=... BANK_DIR=... DERIVED_DIR=... bash bench/hub/run_matrix.sh
source "$(dirname "$0")/lib.sh"
cd "$ROOT"
bash bench/hub/run_baselines.sh
bash bench/hub/run_abr.sh
python -m eval.aggregate --results-dir "$RESULTS" --out "$RESULTS/aggregate.json"
for split in ${SPLITS:-qualitative throughput_1k throughput_8k}; do
  for c in ${CONCURRENCY:-1 4 16}; do
    python -m eval.plots --aggregate "$RESULTS/aggregate.json" --split "$split" --concurrency "$c" --out-dir "$RESULTS/plots"
  done
done
