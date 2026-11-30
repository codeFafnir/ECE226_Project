"""Layer-wise BF16 reference dists match HF teacher-forced log-probs on the tiny checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

from abrmoe.model.config import tiny_test_config
from eval.continuations import Continuation
from eval.quality.teacher_forced import compare_sequences
from eval.reference_bf16 import reference_pass
from tests.test_p4_pipeline import _write_hf_checkpoint


def test_reference_pass_matches_hf(tmp_path: Path) -> None:
    hf, ckpt = _write_hf_checkpoint(tmp_path)
    cfg = tiny_test_config()
    g = torch.Generator().manual_seed(3)
    items = [
        Continuation(
            prompt_id=f"p{i}", category="c",
            prompt_ids=torch.randint(0, cfg.vocab_size, (n_p,), generator=g).tolist(),
            ref_ids=torch.randint(0, cfg.vocab_size, (n_c,), generator=g).tolist(),
        )
        for i, (n_p, n_c) in enumerate([(5, 7), (11, 3)])
    ]
    refs = reference_pass(ckpt, items, 4, torch.device("cpu"), torch.float32)
    for c, r in zip(items, refs):
        seq = torch.tensor([c.prompt_ids + c.ref_ids])
        with torch.no_grad():
            lp = torch.log_softmax(hf(seq).logits[0].float(), dim=-1)
        start = len(c.prompt_ids)
        assert len(r.dists) == len(c.ref_ids)
        for j, d in enumerate(r.dists):
            row = lp[start + j - 1]
            assert d.token_id == c.ref_ids[j]
            assert abs(d.logprob - float(row[d.token_id])) < 1e-4
            assert d.rank == int((row > row[d.token_id]).sum()) + 1
            top = row.topk(4).indices.tolist()
            assert set(top) <= set(d.topk) and d.token_id in d.topk
        assert compare_sequences(c.prompt_id, c.category, r.dists, r.dists).mean_kl == 0.0
