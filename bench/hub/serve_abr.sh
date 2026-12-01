# Sourced helper: start_abr <tag> <budget_gb> <policy> <static_rung>; same return contract as start_server.
# Needs BANK_DIR, DERIVED_DIR. Slot counts come from the budget; vLLM gets the same budget as its memory cap.
NONEXPERT_GB="${NONEXPERT_GB:-3.5}"
KV_RESERVE_GB="${KV_RESERVE_GB:-3}"
P1_FRAC="${P1_FRAC:-0.6}"

start_abr() {
  local tag="$1" budget="$2" policy="$3" rung="$4" overrides
  mkdir -p "$RESULTS/abr_stats"
  overrides=$(python -m abrmoe_vllm.slots --bank-dir "$BANK_DIR" --budget-gb "$budget" \
    --nonexpert-gb "$NONEXPERT_GB" --kv-reserve-gb "$KV_RESERVE_GB" --p1-frac "$P1_FRAC" \
    --policy "$policy" --static-rung "$rung" --stats-path "$RESULTS/abr_stats/${tag}.json") || return 2
  python -c "import abrmoe_vllm.plugin" || return 2
  ABRMOE_OVERRIDES="$overrides" start_server "$tag" "$DERIVED_DIR" --quantization abrmoe --enforce-eager \
    --dtype bfloat16 --gpu-memory-utilization "$(util_for_budget "$budget")" --max-model-len "$MAXLEN"
}
