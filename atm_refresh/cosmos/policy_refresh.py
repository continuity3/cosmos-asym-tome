"""Action-attention ATM-Refresh for one five-evaluation Cosmos Policy RoboCasa request.

Usage: with Refresh(model.net, "refresh") as st: result = get_action(...)
Read st.summary() after the request. No parameters or persistent model state change.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

import torch
from torch import Tensor

GRID = 14 * 14
N = 11 * GRID
ACT = slice(5 * GRID, 6 * GRID)
START, STOP = 7 * GRID, 10 * GRID
VIS = STOP - START
CORE, ROTATE = 49, 31


def action_score(q: Tensor, k: Tensor) -> Tensor:
    """Average post-RoPE action-query probabilities, normalized over all 2,156 keys."""
    if q.ndim != 4 or q.shape != k.shape or q.shape[:2] != (1, N):
        raise ValueError(f"Expected native BSHD, got {q.shape} / {k.shape}")
    with torch.autocast(device_type=q.device.type, enabled=False):
        qa = q.detach()[:, ACT].transpose(1, 2).float()
        kt = k.detach().permute(0, 2, 3, 1).float()
        probs = ((qa @ kt) * (q.size(-1) ** -0.5)).softmax(dim=-1)
        return probs[..., START:STOP].mean((0, 1, 2)).reshape(3, GRID)


def partition(score: Tensor, all_rows: bool) -> tuple[dict, list]:
    """Rank each camera separately. Build two plans using only genuine per-row anchors."""
    if score.shape != (3, GRID) or not bool(torch.isfinite(score).all()):
        raise ValueError("Invalid camera attention scores")
    dev = score.device
    order = score.argsort(dim=-1, descending=True, stable=True)
    offsets = torch.arange(3, device=dev)[:, None] * GRID
    core = order[:, :CORE]
    other = order[:, CORE:].sort(dim=-1).values
    ids = torch.arange(N, device=dev)
    last = torch.ones(VIS, device=dev, dtype=torch.long)
    prev = torch.zeros_like(last)
    plans = {}
    for step in (2, 3):
        span = (step - 2) * ROTATE
        rot = other[:, span : span + ROTATE]
        if all_rows:
            fa = ids[:VIS]
            idle = ids[:0]
        else:
            fa = (torch.cat((core, rot), dim=1) + offsets).flatten().sort().values
            rb = torch.cat((other[:, :span], other[:, span + ROTATE :]), dim=1)
            idle = (rb + offsets).flatten()
        active = torch.cat((ids[:START], fa + START, ids[STOP:]))
        masked = idle + START
        if not torch.equal(torch.cat((active, masked)).sort().values, ids):
            raise ValueError("Duplicate or missing row in partial refresh")
        anchor = last.index_select(0, idle)
        ratio = (step - anchor).float() / (anchor - prev.index_select(0, idle)).float()
        if not bool(torch.isfinite(ratio).all()):
            raise ValueError("Invalid row ages")
        plans[step] = (active, masked, fa, idle, ratio.reshape(1, -1, 1))
        prev.index_copy_(0, fa, last.index_select(0, fa))
        last.index_fill_(0, fa, step)
    return plans, core.cpu().tolist()


class Refresh:
    """One-shot scoped adapter. The original block performs all norm, modulation and gating."""

    def __init__(self, net: Any, mode: str = "refresh") -> None:
        if mode not in ("refresh", "all", "full"):
            raise ValueError(mode)
        self.net, self.mode = net, mode
        self.pattern = "FFFFF" if mode == "full" else "FFPPF"
        self.layers = len(net.blocks)
        self.calls = 0
        self.partial: list[dict] = []
        self._patches: list[tuple] = []
        self._hist: dict[tuple, tuple[Tensor, ...]] = {}
        self._scores: list[Tensor] = []
        self._plans: dict = {}
        self._seen = 0
        self._score_layers = 0
        self._hash: str | None = None
        self._module_calls = 0
        self._entered = False

    def _patch(self, obj: Any, key: str, factory: Callable) -> None:
        """Restore the precise instance or inherited binding, including after exceptions."""
        original = getattr(obj, key)
        self._patches.append((obj, key, key in vars(obj), vars(obj).get(key)))
        setattr(obj, key, factory(original))

    def _observe(self, layer: int, part: int) -> int:
        """Reject missing or repeated layers instead of accidentally sharing CFG histories."""
        if self._seen != 3 * layer + part:
            raise RuntimeError(f"Unexpected Cosmos call order {layer}/{part} after {self._seen}")
        if not self._seen:
            self.calls += 1
            if self.calls > len(self.pattern):
                raise RuntimeError("Expected exactly five single-branch denoiser calls")
        self._seen = (self._seen + 1) % (3 * self.layers)
        self._module_calls += 1
        return self.calls - 1

    def _freeze(self) -> None:
        """Freeze the request partition after all second-evaluation attention scores."""
        if len(self._scores) != self.layers:
            raise RuntimeError("Missing attention observation")
        score = torch.stack(self._scores).mean(dim=0)
        self._score_layers = len(self._scores)
        self._scores.clear()
        self._plans, core = partition(score, self.mode == "all")
        self._hash = hashlib.sha256(json.dumps(core, separators=(",", ":")).encode()).hexdigest()
        for step, (a, b, fa, _, _) in self._plans.items():
            self.partial.append(
                dict(
                    step=step,
                    A=a.numel(),
                    B=b.numel(),
                    kv=N,
                    future_active=fa.numel(),
                    per_camera=fa.numel() // 3,
                )
            )

    def _wrap(self, layer: int, part: int) -> Callable:
        """SA wraps compute_attention, CA and MLP wrap their pre-gate output paths."""
        key = (layer, part)

        def factory(original: Callable) -> Callable:
            def call(x: Tensor, *args: Any, **kw: Any) -> Tensor:
                i = self._observe(layer, part)
                if self.mode == "full" or i == 4:
                    return original(x, *args, **kw)
                if i < 2:
                    if i == 1 and part == 0:
                        k = args[0] if args else kw["k"]
                        self._scores.append(action_score(x, k))
                        if layer == self.layers - 1:
                            self._freeze()
                    out = original(x, *args, **kw)
                    if part == 2 and out.shape[1:-1] != (11, 14, 14):
                        raise ValueError(f"Unexpected RoboCasa grid {out.shape}")
                    flat = out.reshape(1, N, -1)
                    # Slicing without cloning would keep the full model output storage alive.
                    self._hist[key] = (*self._hist.get(key, ()), flat[:, START:STOP].detach().clone())
                    return out

                active, masked, fa, idle, ratio = self._plans[i]
                # SA enters here with native BSHD after Q/K norm and fused RoPE.
                # Only Q is gathered; full current K/V retain all positions in original order.
                if part == 0:
                    k = args[0] if args else kw["k"]
                    if x.shape != k.shape or x.shape[:2] != (1, N) or kw.get("kv_cache_cfg") is not None:
                        raise ValueError("Expected unsharded, cache-free full K/V")
                src = x.reshape(1, N, -1) if part == 2 else x
                compact = src.index_select(1, active)
                if part == 2 and active.numel() == N:
                    compact = compact.reshape_as(x)
                actual = original(compact, *args, **kw).reshape(1, active.numel(), -1)
                prev, last = self._hist[key]
                if actual.size(-1) != last.size(-1):
                    raise RuntimeError("Incompatible forecast channels")
                full = actual.new_empty(1, N, actual.size(-1))
                full.index_copy_(1, active, actual)
                if idle.numel():
                    anchor = last.index_select(1, idle).float()
                    slope = anchor - prev.index_select(1, idle).float()
                    full.index_copy_(1, masked, (anchor + ratio * slope).to(actual.dtype))
                if i == 2:
                    prev.index_copy_(1, fa, last.index_select(1, fa))
                    last.index_copy_(1, fa, actual[:, START : START + fa.numel()].detach())
                else:
                    # Last partial step. The final real pass needs no history.
                    del self._hist[key]
                return full.reshape_as(x) if part == 2 else full

            return call

        return factory

    def __enter__(self) -> Refresh:
        if self._entered or not self.layers:
            raise RuntimeError("Expected a fresh Refresh instance with DiT blocks")
        self._entered = True
        try:
            for n, block in enumerate(self.net.blocks):
                sa = block.self_attn
                if getattr(sa, "qkv_format", "bshd") != "bshd" or getattr(sa, "backend", None) == "i4":
                    raise RuntimeError("Requires dense global BSHD attention")
                self._patch(sa, "compute_attention", self._wrap(n, 0))
                self._patch(block.cross_attn, "forward", self._wrap(n, 1))
                self._patch(block.mlp, "forward", self._wrap(n, 2))
        except BaseException:
            self._restore()
            raise
        return self

    def _restore(self) -> None:
        while self._patches:
            obj, key, had, old = self._patches.pop()
            if had:
                setattr(obj, key, old)
            else:
                delattr(obj, key)
        self._hist.clear()
        self._scores.clear()
        self._plans.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._restore()
        if exc_type is None and (
            self.calls != 5 or self._seen or self._module_calls != 15 * self.layers
        ):
            raise RuntimeError(f"Incomplete Cosmos request: {self.summary()}")

    def summary(self) -> dict:
        """Return a JSON-compatible request ledger without retaining any GPU data."""
        return dict(
            mode=self.mode,
            pattern=self.pattern,
            calls=self.calls,
            layers=self.layers,
            module_calls=self._module_calls,
            score_layers=self._score_layers,
            score_step=1 if self._score_layers else None,
            tokens=N,
            partial=self.partial,
            partition_sha256=self._hash,
            action_slot=5,
            future_slots=[7, 8, 9],
            qkv="native_full",
            activation_dtype="native",
        )
