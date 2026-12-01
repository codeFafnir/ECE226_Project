"""Two-slot prefetch buffer. Copies run on a side stream so they can overlap compute."""

from __future__ import annotations

from collections.abc import Callable

import torch


class OverlapBuffer:
    """prefetch / wait / release with step % 2, matching PrefillDoubleBuffer.

    `copy_fn` runs on a side CUDA stream when the device is CUDA. The CPU path
    runs it inline, so the following wait is always a hit.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.layer_of: list[int | None] = [None, None]
        self.ready = [False, False]
        self.counts = [0, 0]
        self.events: list[torch.cuda.Event | None] = [None, None]

    def prefetch(self, layer_id: int, step: int, n: int, copy_fn: Callable[[], None]) -> None:
        buf = step % 2
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                copy_fn()
            event = torch.cuda.Event()
            event.record(self.stream)
            self.events[buf] = event
        else:
            copy_fn()
            self.events[buf] = None
        self.layer_of[buf] = layer_id
        self.ready[buf] = True
        self.counts[buf] = n

    def wait(self, layer_id: int, step: int) -> str:
        """'hit' if the copy already finished, 'late' if wait blocked, 'none' if empty."""
        buf = step % 2
        if not self.ready[buf] or self.layer_of[buf] != layer_id:
            return "none"
        event = self.events[buf]
        kind = "hit" if event is None or event.query() else "late"
        if kind == "late" and event is not None:
            event.synchronize()
        self.ready[buf] = False
        return kind

    def release(self, layer_id: int, step: int) -> None:
        buf = step % 2
        if self.layer_of[buf] == layer_id:
            self.ready[buf] = False
            self.counts[buf] = 0
