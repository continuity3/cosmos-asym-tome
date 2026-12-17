"""Select future positions using action-to-vision attention in the second full evaluation."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator
from unittest.mock import patch

import torch
from torch import Tensor

from atm_refresh.wam.refresh import FULL, GR1


def plan(fg: Tensor) -> list:
    """Two future frames share a 30-position core and a rotating 19-position complement."""
    if fg.shape != (30,) or fg.dtype != torch.long:
        raise ValueError("Expected 30 unique spatial indices")
    dev = fg.device
    grid = torch.arange(120, device=dev)
    bg = grid[~torch.isin(grid, fg)]
    assert bg.numel() == 90
    clock = torch.full((240,), -1, device=dev, dtype=torch.long)
    prev = clock.clone()
    result = []
    n = 0
    for i in range(10):
        if i in FULL["refresh"]:
            result.append(None)
            prev, clock = clock, torch.full_like(clock, i)
        else:
            rot = bg.index_select(0, (torch.arange(90, device=dev) + 19 * n) % 90)
            a0 = torch.cat((fg, rot[:19])).sort().values
            b0 = rot[19:].sort().values
            a = torch.cat((a0, a0 + 120))
            b = torch.cat((b0, b0 + 120))
            t = clock.index_select(0, b)
            scale = ((i - t).float() / (t - prev.index_select(0, b)).float()).view(1, 1, -1, 1)
            result.append((a, b, scale))
            prev.index_copy_(0, a, clock.index_select(0, a))
            clock.index_fill_(0, a, i)
            n += 1
    return result


def score(q: Tensor, k: Tensor, mask: Tensor | None, heads: int, dim: int) -> Tensor:
    """Native post-RoPE action queries. Normalize over every key, then combine two future frames."""
    a = q[:, -32:].reshape(1, 32, heads, dim).transpose(1, 2).float()
    b = k.reshape(1, 392, heads, dim).transpose(1, 2).float()
    z = (a @ b.transpose(-2, -1)) * dim ** (-0.5)
    if mask is not None:
        z = z.masked_fill(~mask[-32:], -torch.inf)
    return z.softmax(dim=-1)[..., 120:360].mean((0, 1, 2)).reshape(2, 120).sum(0)


class Online(GR1):
    """Observe the second real forward without altering the SDPA computation."""

    def __init__(self, arch: Any) -> None:
        super().__init__(arch, "refresh")
        self.scores: list[Tensor] = []
        self.fg: Tensor | None = None
        self.rank: Tensor | None = None

    def loop(self, v: Any, a: Any, **kw: Any) -> tuple:
        if self.i != 1:
            return super().loop(v, a, **kw)
        mix = self.d._mixed_attention

        def tap(q: Tensor, k: Tensor, w: Tensor, m: Tensor | None) -> Tensor:
            if q.size(1) == 392 and k.size(1) == 392:
                assert m is not None and m.shape == (392, 392) and m.dtype == torch.bool
                self.scores.append(score(q, k, m, self.d.num_heads, self.d.head_dim))
            return mix(q, k, w, m)

        with patch.object(self.d, "_mixed_attention", tap):
            states = super().loop(v, a, **kw)
        assert len(self.scores) == 30
        self.weight = torch.stack(self.scores).mean(0)
        self.rank = self.weight.argsort(descending=True, stable=True)
        self.fg = self.rank[:30]
        self.plan = plan(self.fg)
        return states


@contextmanager
def install(arch: Any, enabled: bool = True) -> Iterator[Online | None]:
    """Patch a single ten-step generation and always restore the original method."""
    if not enabled:
        yield None
        return
    state = Online(arch)
    with patch.object(state.d, "run_joint_loop", state.loop):
        yield state
        assert "".join(state.calls) == "FFPPPFPPPF"


def validate_plan(p: list, fg: Tensor) -> list:
    """Check partition, original order, aging, every genuine history update, rotation counts."""
    assert len(p) == 10
    clock = [[] for _ in range(240)]
    signature = []
    core = set(fg.tolist())
    assert len(core) == 30
    for t, row in enumerate(p):
        if t in (0, 1, 5, 9):
            assert row is None
            ids = list(range(240))
        else:
            a, b, scale = row
            ids = a.tolist()
            idle = b.tolist()
            assert len(ids) == 98 and len(idle) == 142 and sorted(ids + idle) == list(range(240))
            assert ids == sorted(ids) and idle == sorted(idle) and core.issubset(ids)
            assert [x + 120 for x in ids[:49]] == ids[49:]
            ages = [(t - clock[x][-1], clock[x][-1] - clock[x][-2]) for x in idle]
            assert all(abs(x - u / v) < 1e-6 for x, (u, v) in zip(scale.flatten().tolist(), ages))
            signature.append(sorted(ages))
        for i in ids:
            clock[i].append(t)
    assert set(i for i in range(120) if len(clock[i]) == 10) == core
    assert sorted(map(len, clock)) == [5] * 132 + [6] * 48 + [10] * 60
    return signature
