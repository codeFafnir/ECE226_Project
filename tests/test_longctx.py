"""Long-context data builders and NIAH scoring."""

from __future__ import annotations

import pytest

from eval.datasets.longctx import make_doc_requests, make_niah, split_scored
from eval.niah import is_correct


def _encode(text: str) -> list[int]:
    return [ord(c) % 997 + 1000 for c in text]


def test_doc_windows_exact_length_and_deterministic() -> None:
    streams = [list(range(50_000)), list(range(100_000, 130_000))]
    a = make_doc_requests(streams, [4096, 8192], 3, 0, 1)
    b = make_doc_requests(streams, [4096, 8192], 3, 0, 1)
    assert [r.prompt_id for r in a] == [r.prompt_id for r in b]
    assert all(len(r.prompt_ids) == int(r.category[3:]) for r in a)
    assert len({tuple(r.prompt_ids[:2]) for r in a}) == len(a)
    with pytest.raises(ValueError):
        make_doc_requests(streams, [40_000], 3, 0, 1)


def test_perf_requests_share_prompts_with_docs() -> None:
    streams = [list(range(50_000))]
    docs = make_doc_requests(streams, [4096], 2, 0, 1)
    perf = make_doc_requests(streams, [4096], 2, 0, 128)
    assert [d.prompt_ids for d in docs] == [p.prompt_ids for p in perf] and perf[0].max_tokens == 128


def test_split_scored() -> None:
    req = make_doc_requests([list(range(10_000))], [4096], 1, 0, 1)[0]
    s = split_scored(req, 1000)
    assert len(s.prompt_ids) == 3096 and len(s.cont_ids) == 1000
    assert s.prompt_ids + s.cont_ids == req.prompt_ids
    with pytest.raises(ValueError):
        split_scored(req, 4096)


def test_niah_length_depth_and_answer() -> None:
    filler = [5] * 20_000
    items = make_niah(filler, _encode, [1, 2], [3], [4096, 8192], [0.1, 0.9], [0, 1])
    assert len(items) == 8
    assert all(len(i.prompt_ids) == i.length for i in items)
    for i in items:
        needle = _encode(f"The secret passcode is {i.answer}. Remember it.")
        pos = next(p for p in range(len(i.prompt_ids)) if i.prompt_ids[p : p + len(needle)] == needle)
        assert abs(pos / i.length - i.depth) < 0.05  # depth is relative to the haystack, not the whole prompt
    assert len({i.answer for i in items}) > 1


def test_is_correct() -> None:
    assert is_correct("The passcode is 7 3 9 4 1.", "73941")
    assert not is_correct("I do not know", "73941")
