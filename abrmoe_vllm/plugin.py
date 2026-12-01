"""vLLM out-of-tree quantization plugin: serves Qwen3-MoE experts from ABR-MoE plane banks.

Written against vLLM's FusedMoEMethodBase/QuantizationConfig surface; the exact `apply` calling
convention differs across versions, so routing inputs are resolved by `resolve_routing`.
Verified on the hub only (see docs/vllm_api_notes.md for the installed signatures).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from abrmoe.quant.bank import BankMeta
from abrmoe_vllm.routing import layer_index, resolve_routing
from abrmoe_vllm.runtime import AbrConfig, AbrRuntime

OVERRIDES_ENV = "ABRMOE_OVERRIDES"
_RUNTIME: AbrRuntime | None = None


def get_runtime(cfg: AbrConfig, device: torch.device, dtype: torch.dtype) -> AbrRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = AbrRuntime(cfg, device, dtype)
    return _RUNTIME


class AbrMoEMethod(FusedMoEMethodBase):
    """Experts come from the plane bank; the layer owns no expert parameters."""

    def __init__(self, moe: FusedMoEConfig, cfg: AbrConfig, layer: int, last_layer: int) -> None:
        super().__init__(moe)
        self.cfg = cfg
        self.layer_idx = layer
        self.last_layer = last_layer
        self.num_experts = moe.num_experts
        self.top_k = moe.experts_per_token

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        layer.abr_hidden_size = hidden_size  # no parameters: expert tensors are absent from the derived checkpoint

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dev = torch.device("cuda", torch.cuda.current_device())
        get_runtime(self.cfg, dev, torch.bfloat16)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        # Signature matches FusedMoEMethodBase.apply in vLLM 0.34.0.
        del shared_experts, shared_experts_input
        rt = get_runtime(self.cfg, x.device, x.dtype)
        out = rt.apply_layer(self.layer_idx, x, topk_ids, topk_weights.to(dtype=x.dtype))
        if self.layer_idx == self.last_layer:
            rt.end_step()
        return out


@register_quantization_config("abrmoe")
class AbrQuantConfig(QuantizationConfig):
    def __init__(self, cfg: AbrConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_layers = BankMeta.model_validate_json((Path(cfg.bank_dir) / "meta.json").read_text()).num_layers

    @classmethod
    def get_name(cls) -> str:
        return "abrmoe"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AbrQuantConfig:
        merged = {k: v for k, v in config.items() if k != "quant_method"}
        merged.update(json.loads(os.environ.get(OVERRIDES_ENV, "{}")))
        return cls(AbrConfig.model_validate(merged))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Any:
        if isinstance(layer, FusedMoE):
            return AbrMoEMethod(layer.moe_config, self.cfg, layer_index(prefix), self.num_layers - 1)
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


def register_plugin() -> None:
    """Entry-point hook: importing this module registers the 'abrmoe' quantization config."""
    return None
