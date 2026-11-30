"""One-shot experiment for a Jupyter kernel: tests, policy sim, tiny forward, GPU probe.

Run from the repo root, or from any notebook via %run on this file.
Does not load Qwen weights, MixedKVManager, or the Triton kernel.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from pydantic import BaseModel

from abrmoe.model.config import tiny_test_config
from abrmoe.model.model import Qwen3MoeLM, make_default_kv
from abrmoe.sim.simulator import SimConfig, run_sim
from bench.probe_ada import main as probe_gpu


class SimRow(BaseModel):
    policy: str
    stall_s: float
    quality_proxy: float
    bytes_moved: int
    final_q_m: float
    actions: int


class ForwardRow(BaseModel):
    device: str
    dtype: str
    logits_shape: list[int]
    new_token_ids: list[int]
    seconds: float


class ExperimentReport(BaseModel):
    gpu: str
    pytest_returncode: int
    sim: list[SimRow]
    forward: ForwardRow
    probe_path: str
    limits: list[str]


def run_tests(root: Path, python: str) -> int:
    proc = subprocess.run([python, "-m", "pytest", "tests", "-q"], cwd=root)
    return proc.returncode


def run_policy_sweep(steps: int, seed: int) -> list[SimRow]:
    rows: list[SimRow] = []
    for policy in ("abr", "lru", "hobbit"):
        result = run_sim(
            SimConfig(
                num_layers=4,
                num_experts=16,
                steps=steps,
                expert_bytes_per_plane=1_000_000,
                b_soft=8_000_000,
                b_hard=12_000_000,
                pcie_bw=25e9,
                disk_bw=3e9,
                v=1.0,
                hysteresis=1.2,
                policy=policy,
            ),
            seed,
        )
        rows.append(SimRow(policy=policy, **result.model_dump()))
    return rows


def run_tiny_forward(
    device: torch.device,
    dtype: torch.dtype,
    prompt_tokens: int,
    new_tokens: int,
    seed: int,
) -> ForwardRow:
    torch.manual_seed(seed)
    cfg = tiny_test_config()
    model = Qwen3MoeLM(cfg, None, device, dtype)
    model.init_weights(seed)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, prompt_tokens), device=device)
    kv = make_default_kv(cfg, 1, prompt_tokens + new_tokens + 8, device, dtype)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model.forward(ids, kv, None)
        generated = model.generate(ids, kv, new_tokens, 0.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    new_ids = generated[0, prompt_tokens:].detach().cpu().tolist()
    return ForwardRow(
        device=str(device),
        dtype=str(dtype),
        logits_shape=list(logits.shape),
        new_token_ids=[int(x) for x in new_ids],
        seconds=time.perf_counter() - t0,
    )


def main() -> None:
    os.chdir(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    report = ExperimentReport(
        gpu=gpu,
        pytest_returncode=run_tests(ROOT, sys.executable),
        sim=run_policy_sweep(64, 0),
        forward=run_tiny_forward(device, dtype, 16, 4, 0),
        probe_path=str(ROOT / "bench" / "results" / "probe.json"),
        limits=[
            "tiny random weights, not Qwen3-30B-A3B",
            "contiguous BF16 KV only; MixedKVManager crashes inside forward",
            "Triton nested MoE kernel is not implemented",
            "sim quality_proxy is a constant, not measured distortion",
        ],
    )
    probe_gpu()
    out = ROOT / "bench" / "results" / "jupyter_experiment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(), indent=2))
    print(json.dumps(report.model_dump(), indent=2))
    print(out)
    if report.pytest_returncode != 0:
        sys.exit(report.pytest_returncode)


if __name__ == "__main__":
    main()
