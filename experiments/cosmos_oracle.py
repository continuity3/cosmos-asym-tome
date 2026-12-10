"""Fixed visual-token Oracle for the official Cosmos Policy nine-slot DiT.

This is an inference-only, spatial fixed grouping ablation, not a learned ToMe
matcher.  Slots 0/1/4/5/8 retain every token.  Slots 2/3 are irreversibly averaged
at the region entrance: their high-frequency entry residual is discarded.  They
remain compressed through the selected blocks and are repeated only once at the
full-grid region boundary, because the official tail and final_layer require a
rectangular nine-slot tensor.  Slots 6/7 instead retain their entry residual and
receive one expanded *region delta* at exit.  No block-by-block unmerge occurs.

The upstream Block broadcasts different AdaLN parameters over nine temporal
slots, so a ragged layout cannot be passed to its rectangular implementation.
The adapter below implements exactly those same operations on a packed tensor,
gathering the already computed nine-slot modulations by a static slot index.  It
calls the original attention modules unchanged, with their original no-mask
backend.  Module __call__ and any FSDP2 pre/post machinery are retained.

There is no proportional-attention mass correction: adding a dense mask would
violate the fused no-mask experiment.  Merged visual keys therefore have one
key's softmax mass.  This approximation and the irreversible current grouping
must be considered when interpreting action/rollout quality.
"""
from __future__ import annotations

from dataclasses import dataclass
import types
from typing import Any

import torch


SLOT_NAMES = (
    "blank", "current_proprio", "current_wrist", "current_primary", "action",
    "future_proprio", "future_wrist", "future_primary", "value",
)
PROTECTED_SLOTS = (0, 1, 4, 5, 8)
CURRENT_VISUAL_SLOTS = (2, 3)
FUTURE_VISUAL_SLOTS = (6, 7)
VISUAL_SLOTS = CURRENT_VISUAL_SLOTS + FUTURE_VISUAL_SLOTS


@dataclass(frozen=True)
class FixedLayout:
    """CPU metadata only; construction never depends on GPU tensor contents."""
    height: int
    width: int
    compression: float
    slot_counts: tuple[int, ...]
    offsets: tuple[int, ...]
    slot_ids: tuple[int, ...]

    @classmethod
    def build(cls, grid=(14, 14), compression=0.5):
        height, width = map(int, grid)
        if height <= 0 or width <= 0:
            raise ValueError("grid dimensions must be positive")
        if compression not in (0, 0.5, 0.75):
            raise ValueError("compression must be 0, 0.5 or 0.75")
        if compression and width % 2:
            raise ValueError("horizontal grouping requires an even width")
        if compression == 0.75 and height % 2:
            raise ValueError("2x2 grouping requires an even height")
        full = height * width
        factor = 1 if compression == 0 else (2 if compression == 0.5 else 4)
        counts = tuple(full // factor if slot in VISUAL_SLOTS else full for slot in range(9))
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        ids = tuple(slot for slot, count in enumerate(counts) for _ in range(count))
        return cls(height, width, float(compression), counts, tuple(offsets), ids)

    @property
    def full_tokens(self):
        return 9 * self.height * self.width

    @property
    def packed_tokens(self):
        return self.offsets[-1]


def _mean_visual(x: torch.Tensor, layout: FixedLayout) -> torch.Tensor:
    """[B,H,W,D] -> [B,visual_tokens,D], preserving the input dtype."""
    batch, height, width, channels = x.shape
    if layout.compression == 0.5:
        return x.reshape(batch, height, width // 2, 2, channels).mean(dim=3).reshape(batch, -1, channels)
    if layout.compression == 0.75:
        return x.reshape(batch, height // 2, 2, width // 2, 2, channels).mean(dim=(2, 4)).reshape(batch, -1, channels)
    return x.reshape(batch, height * width, channels)


def _expand_visual(x: torch.Tensor, layout: FixedLayout) -> torch.Tensor:
    """Inverse assignment of spatial groups; no recovered high frequencies."""
    batch, _, channels = x.shape
    height, width = layout.height, layout.width
    if layout.compression == 0.5:
        return x.reshape(batch, height, width // 2, 1, channels).expand(-1, -1, -1, 2, -1).reshape(batch, height, width, channels)
    if layout.compression == 0.75:
        return x.reshape(batch, height // 2, 1, width // 2, 1, channels).expand(-1, -1, 2, -1, 2, -1).reshape(batch, height, width, channels)
    return x.reshape(batch, height, width, channels)


def merge_slots(x: torch.Tensor, layout: FixedLayout) -> torch.Tensor:
    """Merge once, retaining all protected tokens in their original order."""
    batch, _, _, _, channels = x.shape
    parts = []
    for slot in range(9):
        part = _mean_visual(x[:, slot], layout) if slot in VISUAL_SLOTS else x[:, slot].reshape(batch, -1, channels)
        parts.append(part)
    return torch.cat(parts, dim=1)


def restore_slots(packed: torch.Tensor, entry_full: torch.Tensor,
                  entry_packed: torch.Tensor, layout: FixedLayout) -> torch.Tensor:
    """One region exit: future delta expansion, current absolute expansion."""
    batch, _, channels = packed.shape
    parts = []
    for slot in range(9):
        begin, end = layout.offsets[slot:slot + 2]
        part = packed[:, begin:end]
        if slot in FUTURE_VISUAL_SLOTS:
            delta = part - entry_packed[:, begin:end]
            part = entry_full[:, slot] + _expand_visual(delta, layout)
        elif slot in CURRENT_VISUAL_SLOTS:
            part = _expand_visual(part, layout)
        else:
            part = part.reshape(batch, layout.height, layout.width, channels)
        parts.append(part.unsqueeze(1))
    return torch.cat(parts, dim=1)


def centroid_rope(full_rope: torch.Tensor, layout: FixedLayout) -> torch.Tensor:
    """Precompute raw angle at each spatial centroid, outside timed inference.

Official VideoRopePosition3DEmb returns unwrapped angles affine in (t,h,w),
not sin/cos embeddings.  Their arithmetic group mean is exactly the angle at
the coordinate centroid, including the native FPS/NTK temporal scaling.
    """
    if full_rope.ndim != 4 or full_rope.shape[:3] != (layout.full_tokens, 1, 1):
        raise ValueError("expected official RoPE shape [9*H*W,1,1,head_dim]")
    if not full_rope.is_floating_point():
        raise ValueError("RoPE angles must be floating point")
    source = full_rope[:, 0, 0].reshape(1, 9, layout.height, layout.width, -1)
    return merge_slots(source, layout).reshape(layout.packed_tokens, 1, 1, -1).detach().contiguous()


def _modulation(block, embedding, adaln_lora, x, slot_index, kind):
    modulation = getattr(block, "adaln_modulation_" + kind)(embedding)
    if block.use_adaln_lora:
        modulation = modulation + adaln_lora
    # Upstream converts modulations to x.dtype after the nine-slot projection.
    # This only narrows an existing FP32 embedding if necessary; it never
    # converts BF16 token features to FP32.
    modulation = modulation.type_as(x).index_select(1, slot_index)
    return modulation.chunk(3, dim=-1)


def _packed_block_forward(block, x, embedding, context, rope, adaln_lora, slot_index):
    """Equivalent upstream Block arithmetic on ragged [B,S,D] token data."""
    shift, scale, gate = _modulation(block, embedding, adaln_lora, x, slot_index, "self_attn")
    normalized = block.layer_norm_self_attn(x) * (1 + scale) + shift
    result = block.self_attn(normalized, None, rope_emb=rope, video_size=None, kv_cache_cfg=None)
    x = x + gate * result

    shift, scale, gate = _modulation(block, embedding, adaln_lora, x, slot_index, "cross_attn")
    normalized = block.layer_norm_cross_attn(x) * (1 + scale) + shift
    result = block.cross_attn(normalized, context, rope_emb=rope)
    x = result * gate + x

    shift, scale, gate = _modulation(block, embedding, adaln_lora, x, slot_index, "mlp")
    normalized = block.layer_norm_mlp(x) * (1 + scale) + shift
    return x + gate * block.mlp(normalized)


class CachedCosmosRoPE:
    """Share one validated full-grid RoPE cache across Baseline and Oracle.

The original generator contains FPS tensor min/max comparisons.  Reusing the
same captured angle tensor on BOTH arms avoids regeneration and that existing
implicit synchronization.  Capture and compare cached-vs-native Baseline
outputs once in validation, with the actual fixed FPS and fixed grid.
    """
    def __init__(self, net, full_rope, grid=(14, 14)):
        self.net = net
        self.layout = FixedLayout.build(grid, 0)
        centroid_rope(full_rope, self.layout)  # validate before installation
        if getattr(net.pos_embedder, "_cp_group", None) is not None:
            raise ValueError("context-parallel RoPE is unsupported")
        self.full_rope = full_rope.detach().contiguous()
        self.original = net.pos_embedder.forward
        self.installed = False
        self.wrapper = None

    def install(self):
        if self.installed:
            return self
        owner = self
        def cached_forward(module, x_B_T_H_W_C, fps=None):
            if x_B_T_H_W_C.shape[1:4] != (9, owner.layout.height, owner.layout.width):
                raise ValueError("cached Cosmos RoPE requires the validated fixed nine-slot grid")
            return owner.full_rope
        self.wrapper = types.MethodType(cached_forward, self.net.pos_embedder)
        self.net.pos_embedder.forward = self.wrapper
        self.installed = True
        return self

    def close(self):
        if self.installed:
            if self.net.pos_embedder.forward is not self.wrapper:
                raise RuntimeError("another RoPE wrapper replaced this cache")
            self.net.pos_embedder.forward = self.original
            self.installed = False

    def __enter__(self):
        return self.install()

    def __exit__(self, *exc):
        self.close()


class FixedVisualOracle:
    """Reusable region adapter; construction/preparation are outside timing.

Construct separate 50% and 75% instances while no adapter is installed.  Install
and close each around an arm outside the policy timer; never nest adapters.
Block indices are zero-based and block_end is exclusive.  compression=0 and
set_enabled(False) route directly to the original implementation.
    """
    def __init__(self, net, compression=0.5, block_start=2, block_end=None, grid=(14, 14)):
        self.net = net
        self.layout = FixedLayout.build(grid, compression)
        self.block_start = int(block_start)
        self.block_end = len(net.blocks) - 2 if block_end is None else int(block_end)
        if not 0 <= self.block_start < self.block_end <= len(net.blocks):
            raise ValueError("invalid [block_start, block_end) region")
        if getattr(net, "extra_per_block_abs_pos_emb", False):
            raise ValueError("extra absolute position embeddings require a separately validated adapter")
        if getattr(net, "use_wan_fp32_strategy", False):
            raise ValueError("BF16 Oracle requires use_wan_fp32_strategy=False")
        self.blocks = tuple(net.blocks[self.block_start:self.block_end])
        for block in self.blocks:
            if getattr(block, "cp_size", None) not in (None, 1):
                raise ValueError("context parallelism is unsupported for the ragged layout")
            if getattr(block, "use_wan_fp32_strategy", False):
                raise ValueError("selected blocks must not force FP32 token features")
            if getattr(block.self_attn, "backend", None) not in ("transformer_engine", "minimal_a2a", "torch"):
                raise ValueError("only dense no-mask attention backends are supported")
        self.originals = tuple(block.forward for block in self.blocks)
        self.wrappers = []
        self.enabled = True
        self.installed = False
        self.prepared = False
        self.rope = None
        self.slot_index = None
        self._entry = None

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed:
            raise RuntimeError("prepare before installing the adapter")
        if full_rope is None:
            channels = int(self.net.model_channels)
            full_rope = self.net.pos_embedder.generate_embeddings(
                (1, 9, self.layout.height, self.layout.width, channels), fps=fps)
        self.rope = centroid_rope(full_rope, self.layout)
        self.slot_index = torch.tensor(self.layout.slot_ids, device=self.rope.device, dtype=torch.long)
        self.prepared = True
        return self

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled or self.layout.compression == 0:
            return original(x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                            rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                            adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                            extra_per_block_pos_emb=extra_per_block_pos_emb,
                            kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None:
            raise ValueError("this validated Oracle requires no extra position embedding or KV cache")
        if index == 0:
            if x_B_T_H_W_D.shape[1:4] != (9, self.layout.height, self.layout.width):
                raise ValueError("expected the validated nine-slot full grid at region entrance")
            if emb_B_T_D.shape[1] not in (1, 9):
                raise ValueError("expected one or nine AdaLN timesteps")
            packed = merge_slots(x_B_T_H_W_D, self.layout)
            self._entry = (x_B_T_H_W_D, packed)
        else:
            packed = x_B_T_H_W_D[:, 0, 0]
        # A shared timestep is a supported upstream mode; expand is a view.
        embedding = emb_B_T_D.expand(-1, 9, -1) if emb_B_T_D.shape[1] == 1 else emb_B_T_D
        lora = adaln_lora_B_T_3D
        if lora is not None and lora.shape[1] == 1:
            lora = lora.expand(-1, 9, -1)
        packed = _packed_block_forward(block, packed, embedding, crossattn_emb,
                                       self.rope, lora, self.slot_index)
        if index == len(self.blocks) - 1:
            entry_full, entry_packed = self._entry
            self._entry = None
            return restore_slots(packed, entry_full, entry_packed, self.layout)
        return packed[:, None, None]

    def install(self):
        if self.installed:
            return self
        if not self.prepared:
            raise RuntimeError("prepare the centroid RoPE cache outside timing first")
        for block, original in zip(self.blocks, self.originals):
            if block.forward != original:
                raise RuntimeError("another block adapter is installed; nesting is forbidden")
        owner = self
        self.wrappers = []
        for index, (block, original) in enumerate(zip(self.blocks, self.originals)):
            def block_forward(module, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                              rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                              extra_per_block_pos_emb=None, kv_cache_cfg=None,
                              _index=index, _original=original):
                return owner._forward(_index, module, _original, x_B_T_H_W_D,
                                      emb_B_T_D, crossattn_emb, rope_emb_L_1_1_D,
                                      adaln_lora_B_T_3D, extra_per_block_pos_emb, kv_cache_cfg)
            wrapper = types.MethodType(block_forward, block)
            self.wrappers.append(wrapper)
            block.forward = wrapper
        self.installed = True
        return self

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self._entry = None

    def close(self):
        if self.installed:
            for block, wrapper in zip(self.blocks, self.wrappers):
                if block.forward is not wrapper:
                    raise RuntimeError("another wrapper replaced this adapter")
            for block, original in zip(self.blocks, self.originals):
                block.forward = original
            self.installed = False
        self._entry = None

    def metadata(self) -> dict[str, Any]:
        return {
            "kind": "fixed_spatial_visual_oracle", "compression": self.layout.compression,
            "block_start": self.block_start, "block_end_exclusive": self.block_end,
            "compressed_blocks": len(self.blocks), "grid": [9, self.layout.height, self.layout.width],
            "slot_semantics": list(SLOT_NAMES), "protected_slots": list(PROTECTED_SLOTS),
            "current_visual_slots": list(CURRENT_VISUAL_SLOTS), "future_visual_slots": list(FUTURE_VISUAL_SLOTS),
            "tokens_before": self.layout.full_tokens, "tokens_inside_region": self.layout.packed_tokens,
            "slot_counts_inside_region": list(self.layout.slot_counts),
            "full_sequence_token_reduction": 1 - self.layout.packed_tokens / self.layout.full_tokens,
            "merge_count_per_net_call": 1, "region_restore_count_per_net_call": 1,
            "future_restore": "entry_full_plus_expanded_region_delta",
            "current_restore": "irreversible_average_then_repeat_at_full_grid_tail_boundary",
            "current_high_frequency_residual_retained": False,
            "rope": "cached_unwrapped_angle_at_group_centroid",
            "proportional_attention_bias": False,
            "attention_backend_changed": False, "attention_mask": None,
            "diagnostic_hooks": 0, "qk_recomputation": False,
        }

    def __enter__(self):
        return self.install()

    def __exit__(self, *exc):
        self.close()
