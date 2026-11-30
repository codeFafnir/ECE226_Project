#!/usr/bin/env bash
# P7: full matrix. Order matters: baselines create the BF16 reference that every system is scored against.
# Usage: REQ_DIR=... BANK_DIR=... DERIVED_DIR=... bash bench/hub/run_matrix.sh
source "$(dirname "$0")/lib_abr.sh"
cd "$ROOT"
bash bench/hub/run_baselines.sh
bash bench/hub/run_abr.sh
python -m eval.aggregate --results-dir "$RESULTS" --out "$RESULTS/aggregate.json"
# Plots (matplotlib) run locally from aggregate.json; the hub env does not install it.
