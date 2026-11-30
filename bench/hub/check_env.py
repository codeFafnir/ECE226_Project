"""Staged environment check; prints peak RSS after each stage so a crash localizes to one import."""

import resource
import sys


def rss_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def stage(name: str) -> None:
    print(f"[{rss_mb()} MB peak RSS] {name}", flush=True)


stage("start")
import torch  # noqa: E402

stage(f"import torch {torch.__version__} cuda {torch.version.cuda}")
assert torch.cuda.is_available(), "CUDA torch not active: do not continue"
torch.zeros(1, device="cuda")
stage(f"cuda init on {torch.cuda.get_device_name(0)}")
import vllm  # noqa: E402

stage(f"import vllm {vllm.__version__}")
import vllm.model_executor.layers.fused_moe.fused_moe_method_base  # noqa: E402,F401

stage("FusedMoEMethodBase importable")
sys.exit(0)
