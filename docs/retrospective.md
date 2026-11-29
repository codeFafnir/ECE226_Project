# Retrospective log (current state per phase)

## Phase 0 — Documentation discovery
- **Intent**: Allowed APIs list + probe template.
- **Built**: `docs/allowed_apis.md`, this log, probe JSON template.
- **Evidence**: FreeToken paths cited from `/tmp/FreeToken` reads; SPEED-Bench configs verified via HF API earlier; Qwen3-30B-A3B config.json verified.
- **Gaps**: Live Ada pod probes deferred (no GPU on Mac). Template at `bench/results/probe.json`.
- **Decision**: GO (with pod probe TODO on Ada).

## Phase 1 — Scaffold + forward
- **Intent**: uv project, Qwen3-MoE forward, ExpertBackend/KVBackend, reference launchers.
- **Built**: `abrmoe/model/*`, `pyproject.toml`, `.venv` (torch CPU), `bench/launch_references.sh`.
- **Evidence**: `pytest tests/test_model_parity.py` pass (forward shape, generate, deterministic seed).
- **Decision**: GO (HF real-weight parity requires Ada + weights).

## Phase 2 — Evaluation pipeline
- **Intent**: OpenAI server, SPEED-Bench loaders, metrics, loadgen, aggregate/plots.
- **Built**: `abrmoe/server/app.py`, `eval/**`, synthetic SPEED-Bench stub.
- **Evidence**: `tests/test_eval_metrics.py` pass; KL identical ≈ 0.
- **Decision**: GO (live SPEED-Bench download optional).

## Phase 3 — Traces
- **Intent**: routing/attention/Hessian capture.
- **Built**: `abrmoe/traces/capture.py` tiny-model stats path.
- **Evidence**: `tests/test_traces.py` pass.
- **Decision**: GO (full WikiText/SPEED traces on Ada).

## Phase 4 — Nested quant
- **Intent**: Hadamard + GPTQ/HQQ residual planes.
- **Built**: `abrmoe/quant/{hadamard,gptq,planes}.py`.
- **Evidence**: pack/unpack, FWHT involution, residual epsilon non-increasing (`tests/test_quant_kv_store.py`).
- **Decision**: GO.

## Phase 5 — Kernels
- **Intent**: nested MoE + score-emitting attention.
- **Built**: CPU reference `kernels/nested_moe.py`, `attention_ref.py`; Triton stub gated on CUDA.
- **Evidence**: covered via quant/KV/model tests; Triton path documents vLLM wna16 copy target.
- **Decision**: GO (CUDA kernel wiring on Ada).

## Phase 6 — Store / stream
- **Intent**: host/disk banks, plane pools, executor.
- **Built**: `store/host_banks.py`, `store/plane_pools.py`, `stream/executor.py`.
- **Evidence**: LRU pool + demote tests pass.
- **Decision**: GO.

## Phase 7 — Mixed KV
- **Intent**: page tiers, pins, retier/evict, importance.
- **Built**: `kv/manager.py`.
- **Evidence**: pin/retier/attention smoke test pass.
- **Decision**: GO.

## Phase 8 — Policy + sim
- **Intent**: pure Lyapunov decide + baselines + simulator.
- **Built**: `policy/{types,bandwidth,predictor,controller,baselines}.py`, `sim/simulator.py`.
- **Evidence**: `tests/test_policy.py` pass; sim runs in `bench/run_all.sh`.
- **Decision**: GO.

## Phase 9 — Experiments
- **Intent**: integration matrix vs references.
- **Built**: `bench/run_all.sh` offline subset; eval runner writes `bench/results/`.
- **Evidence**: offline run produces aggregate JSON.
- **Decision**: GO (full Ada matrix pending hardware).

## Phase 10 — Final verification
- **Intent**: greps, full pytest, clean script.
- **Evidence**: `pytest` 24 passed; `bash bench/run_all.sh` DONE; no `flashlib`; no `Any` in abrmoe after server fix; `policy/` has no `open`/`cuda`/`torch.save` side effects.
- **Decision**: GO (Ada GPU matrix / Triton wna16 wiring remain hardware-gated follow-ups).
