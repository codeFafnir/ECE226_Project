# ABR-MoE (ECE226 Project)

Adaptive-Bitrate Expert Streaming for Qwen3-30B-A3B, served inside vLLM through an out-of-tree quantization plugin and evaluated on SPEED-Bench.

## Layout

- `abrmoe/` — runtime (model, quant, kernels, store, stream, kv, policy, sim)
- `abrmoe_vllm/` — vLLM plugin (`plugin.py`), serving runtime (`runtime.py`), derived-checkpoint builder, slot planner
- `eval/` — SPEED-Bench loader, load generator, teacher-forced quality scoring, aggregate, plots
- `bench/hub/` — JupyterHub A6000 scripts (setup, baselines, quantize, kernels, ABR runs, gates, matrix)
- `docs/retrospective.md` — what is verified and what is not

## Local (CPU) tests

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q
```

## Hub workflow (RTX A6000, no root)

```bash
bash bench/hub/probe.sh
bash bench/hub/setup.sh ~/venvs/abr && source ~/venvs/abr/bin/activate
HF_HOME=/big/disk bash bench/hub/download.sh
python bench/hub/dump_vllm_api.py            # reconcile abrmoe_vllm/plugin.py with docs/vllm_api_notes.md

export REQ_DIR=... BANK_DIR=... DERIVED_DIR=...   # prepared requests (eval.datasets.prepare_requests), bank, derived checkpoint
bash bench/hub/run_baselines.sh              # BF16 reference + R1 FP8 + R2 BF16 offload
bash bench/hub/quantize.sh                   # bank, per-rung ppl gate, derived checkpoint
bash bench/hub/kernels.sh
bash bench/hub/p6_gate.sh
bash bench/hub/run_matrix.sh                 # baselines + ABR systems, aggregate, plots
```

Serving ABR by hand: `ABRMOE_OVERRIDES='{"policy":"abr","p1_slots":..,"p2_slots":..,"stats_path":".."}' vllm serve $DERIVED_DIR --quantization abrmoe --enforce-eager`.
