#!/usr/bin/env bash
# Offline subset: unit tests + sim sweep. Real SPEED-Bench runs: bench/hub/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
python -m pytest tests -q
python - <<'PY'
from abrmoe.sim.simulator import SimConfig, run_sim
for policy in ("abr", "lru", "hobbit"):
    r = run_sim(SimConfig(
        num_layers=4, num_experts=16, steps=64,
        expert_bytes_per_plane=1_000_000, b_soft=8_000_000, b_hard=12_000_000,
        pcie_bw=25e9, disk_bw=3e9, v=1.0, hysteresis=1.2, policy=policy,
    ), seed=0)
    print(policy, r.model_dump())
PY
echo "DONE (offline subset: tests + sim; real runs live in bench/hub/)"
