"""P0 gate: record the installed vLLM MoE plugin surface so the plugin is written against real signatures."""

from __future__ import annotations

import inspect
from pathlib import Path

import vllm
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.models import qwen3_moe


def main() -> None:
    parts = [f"vllm {vllm.__version__}\n"]
    for obj in (FusedMoEMethodBase, QuantizationConfig, register_quantization_config):
        parts.append(f"\n## {obj.__qualname__}\n{inspect.getsource(obj)}\n")
    parts.append(f"\n## FusedMoE.__init__ signature\n{inspect.signature(FusedMoE.__init__)}\n")
    parts.append(f"\n## FusedMoE.weight_loader\n{inspect.getsource(FusedMoE.weight_loader)}\n")
    parts.append(f"\n## Qwen3MoeModel.load_weights\n{inspect.getsource(qwen3_moe.Qwen3MoeModel.load_weights)}\n")
    out = Path("docs/vllm_api_notes.md")
    out.write_text("".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
