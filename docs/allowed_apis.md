# Allowed APIs (Phase 0)

Sources consulted locally under `/tmp/FreeToken` and public HF/vLLM/SPEED-Bench pages. Do not invent methods beyond this list.

## FreeToken MoE streaming (copy patterns, reimplement without flashlib)

| API / pattern | Location | Notes |
|---|---|---|
| `_BANK_SCHEMAS` | `python/freetoken/moe/offload_cache.py:40-89` | Format → bank role tuple |
| `OffloadMoeCache` state | `offload_cache.py:127-363` | `slot_for_id [L,E]`, `id_of_slot`, `usage`, `step`, hybrid fetch fields |
| `validate_rebuild` / `rebuild` | `offload_cache.py:673-772` | In-place GPU cache resize; cold start; keep host banks |
| Prefill double buffer | `offload_cache.py:837-1110` | `prefetch_prefill_layer`, `wait_prefill_layer`, `release_prefill_layer`, events |
| Hit/miss split | `offload_cache.py:997-1072` `_prefetch_split` | D2D gather hits; batch H2D coalesced miss runs; async floor ~256KB |
| `copy_missing` | `offload_cache.py:1295-1346` | Fused `fast_index_copy_multi_jit` over banks |
| `decode_routing_stats` | `offload_cache.py:1263-1293` | Working set / oracle hit |
| `ensure_experts` | `moe/offload_kernels.py:31-53` | Delegates to flashlib `lru_ensure` — **reimplement LRU in Torch** |
| `ensure_experts_hybrid` + fetch_fraction | `offload_kernels.py:64-95` | `pcie_bw/cpu_bw` split; Q16 fixed point |
| `group_layers` / `split_slots` / `_split_hot` | `moe/pool_policy.py:33-134` | Pool geometry |
| `HostBank` pin-after-fill, O_DIRECT | `moe/host_banks.py:1-120+` | mmap → fill → `cudaHostRegister`; chunked preadv |
| `RowStore` | `kernel/row_store.py` | Disk rows → pinned staging; stream memop sync |
| `fetch_fraction` | `moe/bench_profile.py:116-128` | `pcie_ov/(pcie_ov+cpu_ov)` else `pcie/cpu` |
| `measure_pcie_bw` | `moe/benchbw.py` (~268+) | Host↔device bandwidth probe |

### Anti-patterns (FreeToken)
- Do **not** import `flashlib` (closed pin).
- Do **not** assume `cudaMemcpyBatchAsync` exists; coalesced `cudaMemcpyAsync` / Torch `copy_` OK for ~1.47MB rows.
- Triton has **no** bit-unpack intrinsic — use shifts/masks.
- SDPA/FlashAttention do **not** return probs — emit scores from own kernel.

## HF Qwen3-MoE (transformers `modeling_qwen3_moe.py`)

| API | Contract |
|---|---|
| `Qwen3MoeTopKRouter.forward` | hidden → `(logits, top_weights, top_indices)`; softmax float32; optional `norm_topk_prob` renorm |
| `Qwen3MoeExperts.forward` | `(hidden [T,H], top_k_index [T,K], top_k_weights [T,K]) → [T,H]`; `gate_up_proj [E,2I,H]`, `down_proj [E,H,I]` |
| Attention | q/k RMSNorm on `head_dim`; RoPE; GQA via `repeat_kv` |
| Config fields | `hidden_size`, `moe_intermediate_size`, `num_experts`, `num_experts_per_tok`, `norm_topk_prob`, `head_dim`, `num_attention_heads`, `num_key_value_heads`, `rope_theta`, `rms_norm_eps`, `decoder_sparse_step`, `mlp_only_layers` |
| Chat | disable thinking: `enable_thinking=False` in chat template |

Verified Qwen3-30B-A3B: H=2048, I_moe=768, E=128, topk=8, layers=48, heads=32/4, head_dim=128, max_pos=40960.

## vLLM quantized MoE kernel

- `fused_moe_kernel_gptq_awq` in `vllm/model_executor/layers/fused_moe/fused_moe.py` (~L68+)
- `invoke_fused_moe_wna16_triton_kernel`, `moe_align_block_size`
- Copy pattern for nested planes: accumulate dequantized planes then SwiGLU (linearity of matmul)

## Quantization / KV algorithms (implement from papers)

- GPTQ: column-wise quant + Hessian inverse update (Frantar et al.)
- QuaRot/QuIP#: random Hadamard + signs on weight input dim
- HQQ: min/max group quant without Hessian (calibration-starved experts)
- KIVI: per-channel K, per-token V, residual recent window
- H2O: heavy-hitter + recent; SnapKV: observation window + pool; StreamingLLM: attention sinks

## Evaluation

- `nvidia/SPEED-Bench` configs: `qualitative` (880), `throughput_{1k,2k,8k,16k,32k}` (1536 each); fields `question_id`, `category`, `sub_category`, `turns`, `multiturn`, `source`
- lm-eval: `local-completions` / `local-chat-completions`
- References: vLLM `Qwen/Qwen3-30B-A3B-FP8`; vLLM `--cpu-offload-gb`; llama.cpp `--n-cpu-moe`

## Policy

- BOLA / Neely drift-plus-penalty: maximize `V*Δquality - Q_m*bytes - Q_s*stall`
- ABR bandwidth: harmonic mean of recent transfers

## Platform probes (Ada pod — fill `bench/results/probe.json`)

Record: `cudaHostRegister`, pin caps, O_DIRECT on local NVMe, PCIe H2D GB/s, disk GB/s, `torch.float8_e4m3fn` on sm_89.
