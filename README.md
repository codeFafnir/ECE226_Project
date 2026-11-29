# ABR-MoE (ECE226 Project)

Adaptive-Bitrate Expert Streaming + Attention-Aware Mixed KV Compression for Qwen3-30B-A3B on RTX 6000 Ada.

## Layout

- `abrmoe/` — runtime (model, quant, kernels, store, stream, kv, policy, sim, server)
- `eval/` — SPEED-Bench loaders, quality/perf metrics, aggregate/plots
- `bench/` — reference launchers, probes, `run_all.sh`
- `docs/allowed_apis.md` — Phase 0 verified APIs
- `docs/retrospective.md` — per-phase gates

## Setup (Mac CPU / Ada GPU)

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# On Ada: install CUDA torch + optional triton, then: uv pip install -e ".[dev,cuda]"
```

## Tests / offline demo

```bash
pytest -q
bash bench/run_all.sh
```

## References (Ada)

```bash
bash bench/launch_references.sh r1   # vLLM FP8
bash bench/launch_references.sh r2   # vLLM BF16 CPU offload
```
