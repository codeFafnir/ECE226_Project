# ECE226_Project

Training-free **OSCAR** (*Offline Spectral Covariance-Aware Rotation*) + analytic **OptR** (*Output-Aware Rotation*, [arXiv:2608.02691](https://arxiv.org/abs/2608.02691)) **FP8** (*8-bit Floating Point*, `float8_e4m3fn`) **KV** (*Key-Value*) cache quantization for **Qwen3.5-4B**.

## Architecture & Method

- **Target Model (`Qwen/Qwen3.5-4B`)**: 32-layer 3:1 hybrid stack (24 **Gated DeltaNet** linear-attention layers with fixed recurrent state, 8 full **GQA** [*Grouped-Query Attention*] layers with 16 query heads, 4 KV heads, `head_dim=256`, and partial **RoPE** [*Rotary Position Embedding*] on 64/256 channels).
- **Training-Free Calibration (`oscar_optr_kv.py`)**:
  - Collects disjoint **GPQA-Main** BF16 reasoning traces (`7,234` tokens across 10 sequences, all `>= 328` tokens).
  - Computes OptR's closed-form attention-equivalent key offset (`mu_k = E[K]`, softmax-invariant) and OSCAR's attention-aware second moments (`C_K = Q^T Q`, `C_V = (P V)^T (P V)`).
  - Constructs orthonormal rotations via **KLT** (*Karhunen-Loève Transform*) eigendecomposition, bit-reversal permutation, and **GSR** (*Grouped Sequency-arranged Rotation*) Walsh-Hadamard mixing (`R = U P_br H_gsr`).
  - Applies inverse value rotation `R_V^T` before Qwen3.5's elementwise `sigmoid(gate)` and `o_proj`.
- **FP8 KV Cache (`FP8DynamicCache`)**: Quantizes full-attention KV caches to `torch.float8_e4m3fn` with dynamic per-group `bfloat16` scales while preserving `LinearAttentionLayer` states for Gated DeltaNet layers.

## Setup & Usage

```bash
uv venv --system-site-packages --python /opt/miniconda3/bin/python3 .venv
uv pip install --python .venv/bin/python "kernels>=0.12.0,<0.13"

# Calibrate rotations + run BF16 invariance & FP8 MSE sanity checks
HF_HOME=.cache/huggingface .venv/bin/python run_experiment.py --phase sanity --group-size 256

# Evaluate RULER (4K-24K) across BF16 KV, Naive FP8 KV, and OSCAR+OptR FP8 KV
HF_HOME=.cache/huggingface .venv/bin/python run_experiment.py --phase ruler --ruler-lengths 4096 8192 16384 24576 --ruler-samples 10 --group-size 256

# Evaluate GPQA-Diamond
HF_HOME=.cache/huggingface .venv/bin/python run_experiment.py --phase gpqa --gpqa-limit 40 --gpqa-max-new 1280 --no-gpqa-thinking --group-size 256
```

## Measured Results (`Qwen/Qwen3.5-4B`, RTX 5070 Ti 16 GiB, `group_size=256`)

### Calibration & Sanity Checks
- **BF16 rotation invariance**: `max_logit_diff = 0.1328`, `KL = 0.000324`
- **Key FP8 MSE**: `0.001396` (Naive) -> `0.000957` (OSCAR+OptR, **-31.5%**)
- **Value FP8 MSE**: `0.001330` (Naive) -> `0.001501` (OSCAR+OptR, +12.8%)

### RULER (4K–24K, 120 items/mode: MK-NIAH, MV-NIAH, VT)
| Mode | Overall Acc | 4K | 8K | 16K | 24K | Avg KV @ 24K | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16_kv` | 77.5% | 80.0% | 73.3% | 83.3% | 73.3% | 766.8 MB | 11,950 MB |
| `naive_fp8_kv` | 77.5% | 80.0% | 73.3% | 83.3% | 73.3% | 386.4 MB (-49.6%) | 11,613 MB |
| `oscar_optr_fp8_kv` | 76.7% | 80.0% | 73.3% | 80.0% | 73.3% | 386.4 MB (-49.6%) | 11,617 MB |

### GPQA-Diamond (40 items/mode, `max_new_tokens=1280`)
| Mode | Accuracy | Parsed | Avg KV | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `bf16_kv` | 47.5% (19/40) | 22/40 | 41.08 MB | 8,153 MB |
| `naive_fp8_kv` | 45.0% (18/40) | 21/40 | 20.17 MB | 8,145 MB |
| `oscar_optr_fp8_kv` | 37.5% (15/40) | 19/40 | 20.63 MB | 8,149 MB |

*Key finding*: Unlike uniform INT2 quantization, FP8 (`E4M3`) has logarithmic mantissa precision; dense value mixing (`R_V`) increases FP8 relative error on sparse value channels, whereas key-only centering (`mu_k`) / `R_K + mu_k` reduces held-out logit KL below Naive FP8.
