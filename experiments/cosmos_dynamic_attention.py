"""Inference-only tiled attention with a one-dimensional proportional key bias.

The online-softmax tiling follows the FlashAttention algorithm described by the
official Triton fused-attention tutorial (OpenAI kernel team):
https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
This implementation is deliberately scoped to Cosmos's noncausal BSHD BF16/FP16
self-attention contract. Q/K normalization and RoPE remain upstream. It allocates
only the output; QK tiles, the FP32 online denominator, and numerator stay on chip.
The optional natural-log key bias is read as [S] or [B,S], never as an S-by-S mask.

Importing this file and CPU tests does not require Triton or initialize CUDA.
There is no automatic tuning, compilation, fallback, or host synchronization in
the forward path. Call ``prime`` before recording any policy timing. CUDA parity
and speed are empirical properties, recorded by the separate validation script.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


@dataclass(frozen=True)
class AttentionConfig:
    block_m: int = 64
    block_n: int = 64
    num_warps: int = 4
    num_stages: int = 2

    def __post_init__(self):
        if self.block_m not in (16, 32, 64, 128) or self.block_n not in (32, 64, 128):
            raise ValueError("attention tile dimensions are unsupported")
        if self.num_warps not in (4, 8) or self.num_stages not in (1, 2, 3, 4):
            raise ValueError("unsupported Triton launch configuration")


DEFAULT_CONFIG = AttentionConfig()
TUNING_CONFIGS = tuple(AttentionConfig(*values) for values in (
    (32, 64, 4, 2), (64, 64, 4, 2), (64, 64, 4, 3),
    (64, 32, 4, 2), (128, 64, 4, 2), (64, 128, 4, 2),
    (128, 64, 8, 2), (128, 128, 8, 2)))


if triton is not None:
    @triton.jit
    def _mass_attention_fwd(
        Q, K, V, LogS, O,
        q_b: tl.constexpr, q_s: tl.constexpr, q_h: tl.constexpr,
        k_b: tl.constexpr, k_s: tl.constexpr, k_h: tl.constexpr,
        v_b: tl.constexpr, v_s: tl.constexpr, v_h: tl.constexpr,
        bias_b: tl.constexpr, bias_s: tl.constexpr,
        N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
        SM_SCALE: tl.constexpr, HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row_start = tl.program_id(0) * BLOCK_M
        bh = tl.program_id(1)
        batch, head = bh // H, bh % H
        rows = row_start + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        dims = tl.arange(0, D)
        q = tl.load(Q + batch * q_b + head * q_h + rows[:, None] * q_s + dims[None, :],
                    mask=rows[:, None] < N, other=0)
        maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        denominator = tl.zeros((BLOCK_M,), tl.float32)
        numerator = tl.zeros((BLOCK_M, D), tl.float32)
        # Both scaled QK and natural-log mass enter exp2's base-2 domain.
        log2_e: tl.constexpr = 1.4426950408889634
        for start in range(tl.cdiv(N, BLOCK_N)):
            keys = start * BLOCK_N + cols
            k = tl.load(K + batch * k_b + head * k_h + keys[None, :] * k_s + dims[:, None],
                        mask=keys[None, :] < N, other=0)
            scores = tl.dot(q, k) * (SM_SCALE * log2_e)
            if HAS_BIAS:
                bias = tl.load(LogS + batch * bias_b + keys * bias_s, mask=keys < N, other=0)
                scores += bias[None, :] * log2_e
            scores = tl.where(keys[None, :] < N, scores, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
            probabilities = tl.exp2(scores - next_maximum[:, None])
            correction = tl.exp2(maximum - next_maximum)
            numerator *= correction[:, None]
            v = tl.load(V + batch * v_b + head * v_h + keys[:, None] * v_s + dims[None, :],
                        mask=keys[:, None] < N, other=0)
            numerator = tl.dot(probabilities.to(v.dtype), v, numerator)
            denominator = denominator * correction + tl.sum(probabilities, axis=1)
            maximum = next_maximum
        result = numerator / denominator[:, None]
        destination = O + batch * (N * H * D) + rows[:, None] * (H * D) + head * D + dims[None, :]
        tl.store(destination, result.to(O.dtype.element_ty), mask=rows[:, None] < N)


def validate_contract(q, k, v, log_s=None):
    """Metadata-only validation; it never reads tensor values or syncs CUDA."""
    if q.ndim != 4 or q.shape != k.shape or k.shape != v.shape:
        raise ValueError("expected matching self-attention Q/K/V [B,S,H,D]")
    batch, tokens, heads, dim = q.shape
    if min(batch, tokens, heads) < 1 or dim not in (32, 64, 128):
        raise ValueError("positive B/S/H and head dimension 32, 64, or 128 required")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("matching BF16 or FP16 Q/K/V required")
    if q.device != k.device or k.device != v.device:
        raise ValueError("Q/K/V must be on the same device")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("head dimension must be contiguous")
    if log_s is not None:
        if log_s.shape not in ((tokens,), (batch, tokens)):
            raise ValueError("log_s must be [S] or [B,S]")
        if log_s.device != q.device or log_s.dtype != torch.float32:
            raise ValueError("log_s must be FP32 on the Q/K/V device")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise ValueError("this kernel supports inference only")
    return batch, tokens, heads, dim


def triton_mass_attention(q, k, v, log_s=None, *, scale=None, config=DEFAULT_CONFIG):
    """Return [B,S,H*D], with ``softmax(QK/sqrt(D) + log_s) @ V``.

    ``log_s`` contains *natural* logarithms, and may be a dynamic CUDA tensor.
    The kernel's internal FP32 accumulation is standard attention arithmetic;
    there are no externally materialized FP32 Q/K/V or score tensors.
    """
    batch, tokens, heads, dim = validate_contract(q, k, v, log_s)
    if triton is None or q.device.type != "cuda":
        raise RuntimeError("Triton CUDA is required; no silent reference fallback")
    if not isinstance(config, AttentionConfig):
        raise TypeError("config must be a prepared AttentionConfig")
    if scale is None:
        scale = dim ** -.5
    if not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    output = torch.empty((batch, tokens, heads, dim), device=q.device, dtype=q.dtype)
    bias_b = log_s.stride(0) if log_s is not None and log_s.ndim == 2 else 0
    bias_s = log_s.stride(-1) if log_s is not None else 0
    # Q is a valid unused pointer for the compile-time no-bias specialization.
    _mass_attention_fwd[(triton.cdiv(tokens, config.block_m), batch * heads)](
        q, k, v, q if log_s is None else log_s, output,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], bias_b, bias_s,
        tokens, heads, dim, scale, log_s is not None,
        config.block_m, config.block_n,
        num_warps=config.num_warps, num_stages=config.num_stages)
    return output.view(batch, tokens, heads * dim)


class TritonMassAttentionOp(nn.Module):
    """Drop-in upstream ``attn_op``; callers supply prepared per-key log mass.

    A dynamic oracle can replace ``log_s`` once at denoising step zero, reuse it
    for subsequent steps, and prime every expected token shape before timing.
    Buffer replacement is Python assignment; no copies or synchronization occur.
    """
    def __init__(self, log_s=None, *, config=DEFAULT_CONFIG):
        super().__init__()
        if log_s is not None and (log_s.ndim not in (1, 2) or log_s.dtype != torch.float32):
            raise ValueError("provide a prepared FP32 [S] or [B,S] natural-log bias")
        self.register_buffer("log_s", log_s, persistent=False)
        self.config = config
        self.primed_shapes = set()

    def forward(self, q, k, v):
        return triton_mass_attention(q, k, v, self.log_s, config=self.config)

    def set_log_s(self, log_s):
        if log_s is not None and (log_s.ndim not in (1, 2) or log_s.dtype != torch.float32):
            raise ValueError("provide a prepared FP32 [S] or [B,S] natural-log bias")
        self.log_s = log_s

    def replace_bias_(self, log_s):
        self.set_log_s(log_s)
        return self

    def prime(self, *, batch_size, tokens, heads, head_dim=128,
              dtype=torch.bfloat16, device="cuda", repetitions=3):
        """Compile and warm explicitly outside the policy timing interval."""
        if repetitions < 1:
            raise ValueError("positive priming repetitions required")
        with torch.inference_mode():
            q = torch.zeros((batch_size, tokens, heads, head_dim), device=device, dtype=dtype)
            for _ in range(repetitions):
                self(q, q, q)
            torch.cuda.synchronize(q.device)
        self.primed_shapes.add((batch_size, tokens, heads, head_dim, str(dtype)))
        return self

    def metadata(self):
        return dict(backend="triton_tiled_online_softmax_1d_key_bias", causal=False,
            input_format="BSHD", output_format="BS(HD)", backward_supported=False,
            bias_domain="natural_log", bias_shape=None if self.log_s is None else list(self.log_s.shape),
            materializes_dense_mask=False, materializes_dense_scores=False,
            torch_compile_required=False, tuning=asdict(self.config),
            primed_shapes=[list(shape) for shape in sorted(self.primed_shapes)])

    def set_context_parallel_group(self, *args, **kwargs):
        if (args and args[0] is not None) or kwargs.get("process_group") is not None:
            raise ValueError("single-rank inference only")
