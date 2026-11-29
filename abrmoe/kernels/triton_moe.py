"""Optional Triton nested-plane MoE kernels (CUDA). Falls back to raising if Triton/GPU missing.

Copy-from reference: vLLM fused_moe_kernel_gptq_awq (wna16) — 2-bit unpack via shifts/masks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def triton_available() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        import triton  # noqa: F401

        return True
    except Exception:
        return False


def unpack_2bit_triton_expr_doc() -> str:
    """Documented unpack pattern (no invented intrinsic)."""
    return "(packed >> (2 * nibble)) & 0x3"


def launch_nested_moe_cuda(
    hidden: "torch.Tensor",
    topk_ids: "torch.Tensor",
    topk_weights: "torch.Tensor",
) -> "torch.Tensor":
    """Placeholder entry — implemented when CUDA/triton present on Ada pod."""
    if not triton_available():
        raise RuntimeError(
            "Triton CUDA nested MoE requires GPU+triton; use abrmoe.kernels.nested_moe on CPU"
        )
    raise NotImplementedError("Wire vLLM wna16-style kernel on Ada pod (Phase 5 GPU path)")
