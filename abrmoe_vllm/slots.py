"""Map a GPU memory budget to ABR slot counts and runtime overrides for a serving run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from abrmoe.quant.bank import BankMeta

GIB = 1024**3


class SlotPlan(BaseModel):
    p0_gb: float
    p1_slots: int
    p2_slots: int

    model_config = {"frozen": True}


def plan_slots(
    meta: BankMeta, budget_gb: float, nonexpert_gb: float, kv_reserve_gb: float, p1_frac: float
) -> SlotPlan:
    """P0 for every expert is resident; the remainder (minus non-expert weights and KV/activations) is P1/P2 slots."""
    rows = meta.num_layers * meta.num_experts
    p0_gb = rows * meta.row_bytes / GIB
    free_rows = int((budget_gb - p0_gb - nonexpert_gb - kv_reserve_gb) * GIB // meta.row_bytes)
    if free_rows < 2:
        raise ValueError(
            f"budget {budget_gb} GB leaves {free_rows} plane slots (P0 {p0_gb:.1f} + nonexpert {nonexpert_gb} + kv {kv_reserve_gb})"
        )
    p1 = min(rows, max(1, int(free_rows * p1_frac)))
    p2 = min(rows, max(1, free_rows - p1))
    return SlotPlan(p0_gb=p0_gb, p1_slots=p1, p2_slots=p2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--budget-gb", type=float, required=True)
    ap.add_argument("--nonexpert-gb", type=float, required=True)
    ap.add_argument("--kv-reserve-gb", type=float, required=True)
    ap.add_argument("--p1-frac", type=float, required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--static-rung", type=int, required=True)
    ap.add_argument("--stats-path", required=True)
    args = ap.parse_args()
    meta = BankMeta.model_validate_json((args.bank_dir / "meta.json").read_text())
    plan = plan_slots(meta, args.budget_gb, args.nonexpert_gb, args.kv_reserve_gb, args.p1_frac)
    print(json.dumps({
        "policy": args.policy, "static_rung": args.static_rung, "p1_slots": plan.p1_slots,
        "p2_slots": plan.p2_slots, "stats_path": args.stats_path,
    }))


if __name__ == "__main__":
    main()
