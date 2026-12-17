"""OpenWAM Alpha GR1. First-order per-token forecasts of three submodule outputs."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

FULL = {"refresh": (0, 1, 5, 9), "control": tuple(range(10))}


def predict(last: Tensor, prior: Tensor, alpha: float | Tensor) -> Tensor:
    """Only true evaluations enter history. Forecast before the current native gates."""
    src = last.float()
    return (src + alpha * (src - prior.float())).to(last.dtype)


def gates(block: Any, t: Tensor) -> tuple:
    """Sample or per-token native modulation."""
    return (
        tuple((block.modulation.to(t.dtype) + t).unbind(dim=-2))
        if t.ndim == 4
        else tuple((block.modulation.to(t.dtype) + t).chunk(6, dim=1))
    )


def add(x: Tensor, g: tuple, outs: Tensor) -> Tensor:
    """Preserve BF16 residual addition order."""
    x = x + g[2] * outs[0]
    x = x + outs[1]
    return x + g[5] * outs[2]


class GR1:
    """Scoped MoT loop. Original scheduler, prediction heads and VAE remain intact."""

    def __init__(self, arch: Any, method: str, audit: bool = False) -> None:
        self.d = arch.mot_driver
        self.method = method
        self.audit = audit
        self.i = 0
        self.context = {}
        self.last, self.prev = {}, {}
        self.clean = {}
        self.calls = []
        assert self.d.num_layers == 30 and self.d.attention_mask_mode == "mutual"
        assert arch._compiled_mot_run_joint_loop is None
        assert method in FULL

    def post(
        self,
        key: tuple,
        block: Any,
        attn: Tensor,
        post: dict,
        ctx: Tensor,
        mask: Tensor | None,
        video: bool,
    ) -> tuple:
        """Compute and retain projected self-attention, cross-attention and FFN."""
        cross = block.cross_attn
        if self.i == 0:
            self.context[key] = (cross.norm_k(cross.k(ctx)), cross.v(ctx))
        k, v = self.context[key]
        sa = block.self_attn.o(attn)
        x = post["residual_x"] + post["gate_msa"] * sa
        inp = block.norm3(x) if video else block.context_attn_norm(x)
        q = cross.norm_q(cross.q(inp))
        cm = (
            None
            if mask is None
            else (
                mask[:, None, None, :].expand(-1, 1, q.shape[1], -1)
                if mask.ndim == 2
                else (mask[:, None] if mask.ndim == 3 else mask)
            )
        )
        ca = cross.o(self.d._mixed_attention(q, k, v, cm))
        y = x + ca
        z = block.norm2(y) if video else block.ffn_norm(y)
        ff = block.ffn(z * (1 + post["scale_mlp"]) + post["shift_mlp"])
        return y + post["gate_mlp"] * ff, (sa, ca, ff)

    def record(self, key: tuple, values: tuple) -> None:
        """Keep two actual observations per row, reset at each generation."""
        if key in self.last:
            self.prev[key] = self.last[key]
        self.last[key] = torch.stack(values, 0)

    def loop(self, v: Any, a: Any, **kw: Any) -> tuple:
        """Replace only the joint transformer loop in one native denoising call."""
        d = self.d
        i = self.i
        assert (v.grid_frames, v.grid_height, v.grid_width) == (3, 12, 10)
        assert v.time_mod.shape == (1, 360, 6, 3072) and v.vace_hints is None
        p = a.payload
        assert p.x_action.shape == (1, 32, 1024) and p.context.shape[1] == v.context.shape[1] == 513
        if i == 0:
            self.mask = d._build_attention_mask(360, 32, 120, device=v.hidden_states.device)
            if self.audit:
                assert not self.mask[:120, 120:].any() and self.mask[120:].all()
                self.start = (
                    v.hidden_states[:, :120].clone(),
                    v.time_mod[:, :120].clone(),
                    v.context.clone(),
                    p.context.clone(),
                )
        elif self.audit:
            for x0, x in zip(
                self.start, (v.hidden_states[:, :120], v.time_mod[:, :120], v.context, p.context)
            ):
                assert torch.equal(x0, x), "conditioning varies"
        full = i in FULL[self.method]
        if full:
            mv = self.mask
        else:
            from openwam.model.video_backbone.wan_backbone import (
                rope_apply,
                rope_apply_auto,
            )

            aa, bb, alpha = self.plan[i]
            x = v.hidden_states[:, 120:]
            tm = v.time_mod[:, 120:]
            freq = v.rope_freqs[120:]
            fa = freq.index_select(0, aa)
            mv = self.mask.index_select(
                0, torch.cat([aa + 120, torch.arange(360, 392, device=aa.device)])
            )
        for layer in range(30):
            blk = v.extras["dit"].blocks[layer]
            key = (layer, "v")
            if full:
                qv, kv, vv, vpost = d.vb.pre_attn_at_layer(layer, v)
                if i == 0 and self.method == "refresh":
                    self.clean[layer] = (kv[:, :120].clone(), vv[:, :120].clone())
                if self.audit and self.method == "refresh":
                    assert torch.equal(kv[:, :120], self.clean[layer][0]) and torch.equal(
                        vv[:, :120], self.clean[layer][1]
                    )
            else:
                g = gates(blk, tm)
                z = blk.norm1(x) * (1 + g[1]) + g[0]
                sa = blk.self_attn
                qv = rope_apply_auto(
                    sa.norm_q(sa.q(z.index_select(1, aa))), fa, sa.num_heads, rope_apply
                )
                k = rope_apply_auto(sa.norm_k(sa.k(z)), freq, sa.num_heads, rope_apply)
                kv = torch.cat([self.clean[layer][0], k], 1)
                vv = torch.cat([self.clean[layer][1], sa.v(z)], 1)
                vpost = dict(
                    residual_x=x.index_select(1, aa),
                    gate_msa=g[2].index_select(1, aa),
                    shift_mlp=g[3].index_select(1, aa),
                    scale_mlp=g[4].index_select(1, aa),
                    gate_mlp=g[5].index_select(1, aa),
                )
            qa, ka, va, apost = d.ab.pre_attn_at_layer(layer, a)
            attn = d._mixed_attention(
                torch.cat([qv, qa], 1), torch.cat([kv, ka], 1), torch.cat([vv, va], 1), mv
            )
            vx, parts = self.post(
                key, blk, attn[:, :-32].contiguous(), vpost, v.context, v.context_mask, True
            )
            if full:
                v.hidden_states = vx
                if self.method == "refresh":
                    self.record(key, tuple(z[:, 120:] for z in parts))
            else:
                last, prev = self.last[key], self.prev[key]
                forecast = predict(last.index_select(2, bb), prev.index_select(2, bb), alpha)
                bg = add(
                    x.index_select(1, bb),
                    (None, None, g[2].index_select(1, bb), None, None, g[5].index_select(1, bb)),
                    forecast,
                )
                prev.index_copy_(2, aa, last.index_select(2, aa))
                last.index_copy_(2, aa, torch.stack(parts, 0))
                x = torch.empty_like(x).index_copy_(1, aa, vx).index_copy_(1, bb, bg)
            akey = (layer, "a")
            p.x_action, _ = self.post(
                akey,
                d.ab.blocks[layer],
                attn[:, -32:].contiguous(),
                apost,
                p.context,
                p.context_mask,
                False,
            )
        if full:
            if self.method == "refresh" and i == 0:
                self.clean_final = v.hidden_states[:, :120].clone()
            if self.audit and self.method == "refresh":
                assert torch.equal(self.clean_final, v.hidden_states[:, :120])
        else:
            v.hidden_states = torch.cat([self.clean_final, x], 1)
        self.calls.append("F" if full else "P")
        self.i += 1
        return v, a
