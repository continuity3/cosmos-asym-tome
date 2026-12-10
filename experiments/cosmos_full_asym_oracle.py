"""Full asymmetric fixed grouping for the official nine-slot Cosmos Policy DiT.

This deliberately more aggressive quality ablation is separate from the earlier
visual-only Oracle.  The action slot is never compressed.  Visual slots 2/3/6/7
use spatial 2x2 grouping, while slots 0/1/5/8 use one or four spatial aggregates.
Grouping happens once at region entry and restoration once at region exit.
Current observations retain the previous irreversible-mean convention.  Future
visual and low-dimensional slots instead restore their entry high frequencies
and add the expanded packed region delta in the native token dtype.

The inherited adapter preserves module __call__ machinery and the original
no-mask attention backend.  Neither proportional-mass bias nor QK diagnostic
hooks are added.  This fixed aggregation can change the action distribution and
must not be interpreted as task-quality preservation without rollout evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from cosmos_oracle import (
    CURRENT_VISUAL_SLOTS, FUTURE_VISUAL_SLOTS, SLOT_NAMES, VISUAL_SLOTS,
    FixedLayout, FixedVisualOracle, _expand_visual, _mean_visual,
    _packed_block_forward,
)


LOWDIM_SLOTS = (0, 1, 5, 8)
ACTION_SLOTS = (4,)


@dataclass(frozen=True)
class FullAsymLayout(FixedLayout):
    """Static slot boundaries; spatial group membership never reads CUDA data."""

    lowdim_grid: int = 1

    @classmethod
    def build(cls, grid=(14, 14), lowdim_grid=1):
        visual = FixedLayout.build(grid, 0.75)
        if lowdim_grid not in (1, 2) or isinstance(lowdim_grid, bool):
            raise ValueError("lowdim_grid must be 1 or 2")
        lowdim_grid = int(lowdim_grid)
        if visual.height % lowdim_grid or visual.width % lowdim_grid:
            raise ValueError("low-dimensional groups must evenly tile the grid")
        full = visual.height * visual.width
        counts = tuple(
            full // 4 if slot in VISUAL_SLOTS else
            lowdim_grid * lowdim_grid if slot in LOWDIM_SLOTS else full
            for slot in range(9)
        )
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        ids = tuple(slot for slot, count in enumerate(counts) for _ in range(count))
        return cls(visual.height, visual.width, 0.75, counts, tuple(offsets), ids,
                   lowdim_grid)


def _mean_lowdim(x, layout):
    """Contiguous rectangular pooling: 14x14 -> 1x1 or four 7x7 means."""
    batch, height, width, channels = x.shape
    size = layout.lowdim_grid
    return x.reshape(batch, size, height // size, size, width // size, channels).mean(
        dim=(2, 4)).reshape(batch, size * size, channels)


def _expand_lowdim(x, layout):
    batch, _, channels = x.shape
    size = layout.lowdim_grid
    return x.reshape(batch, size, 1, size, 1, channels).expand(
        -1, -1, layout.height // size, -1, layout.width // size, -1
    ).reshape(batch, layout.height, layout.width, channels)


def merge_full_asym_slots(x, layout):
    """One region entrance, with the action tokens in original row-major order."""
    batch, _, _, _, channels = x.shape
    parts = []
    for slot in range(9):
        if slot in VISUAL_SLOTS:
            part = _mean_visual(x[:, slot], layout)
        elif slot in LOWDIM_SLOTS:
            part = _mean_lowdim(x[:, slot], layout)
        else:
            part = x[:, slot].reshape(batch, -1, channels)
        parts.append(part)
    return torch.cat(parts, dim=1)


def restore_full_asym_slots(packed, entry_full, entry_packed, layout):
    """One region exit; low-dimensional and future slots retain entry residual."""
    batch, _, channels = packed.shape
    parts = []
    for slot in range(9):
        begin, end = layout.offsets[slot:slot + 2]
        part = packed[:, begin:end]
        if slot in FUTURE_VISUAL_SLOTS:
            part = entry_full[:, slot] + _expand_visual(
                part - entry_packed[:, begin:end], layout)
        elif slot in CURRENT_VISUAL_SLOTS:
            part = _expand_visual(part, layout)
        elif slot in LOWDIM_SLOTS:
            part = entry_full[:, slot] + _expand_lowdim(
                part - entry_packed[:, begin:end], layout)
        else:
            part = part.reshape(batch, layout.height, layout.width, channels)
        parts.append(part.unsqueeze(1))
    return torch.cat(parts, dim=1)


def full_asym_centroid_rope(full_rope, layout):
    """Cache affine unwrapped RoPE angles at each spatial group's centroid."""
    if full_rope.ndim != 4 or full_rope.shape[:3] != (layout.full_tokens, 1, 1):
        raise ValueError("expected official RoPE shape [9*H*W,1,1,head_dim]")
    if not full_rope.is_floating_point():
        raise ValueError("RoPE angles must be floating point")
    source = full_rope[:, 0, 0].reshape(1, 9, layout.height, layout.width, -1)
    return merge_full_asym_slots(source, layout).reshape(
        layout.packed_tokens, 1, 1, -1).detach().contiguous()


class FullAsymOracle(FixedVisualOracle):
    """Full fixed grouping, reusing the validated packed Block arithmetic.

The original visual-only implementation remains byte-for-byte unchanged.
Construction and prepare happen before any timing; install/close and enabling
also happen outside each measured get_action call.  block_end is exclusive.
"""

    def __init__(self, net, lowdim_grid=1, block_start=2, block_end=None, grid=(14, 14)):
        super().__init__(net, compression=0.75, block_start=block_start,
                         block_end=block_end, grid=grid)
        self.layout = FullAsymLayout.build(grid, lowdim_grid)

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed:
            raise RuntimeError("prepare before installing the adapter")
        if full_rope is None:
            channels = int(self.net.model_channels)
            full_rope = self.net.pos_embedder.generate_embeddings(
                (1, 9, self.layout.height, self.layout.width, channels), fps=fps)
        self.rope = full_asym_centroid_rope(full_rope, self.layout)
        self.slot_index = torch.tensor(self.layout.slot_ids, device=self.rope.device,
                                       dtype=torch.long)
        self.prepared = True
        return self

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled:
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
            packed = merge_full_asym_slots(x_B_T_H_W_D, self.layout)
            self._entry = (x_B_T_H_W_D, packed)
        else:
            packed = x_B_T_H_W_D[:, 0, 0]
        embedding = emb_B_T_D.expand(-1, 9, -1) if emb_B_T_D.shape[1] == 1 else emb_B_T_D
        lora = adaln_lora_B_T_3D
        if lora is not None and lora.shape[1] == 1:
            lora = lora.expand(-1, 9, -1)
        packed = _packed_block_forward(block, packed, embedding, crossattn_emb,
                                       self.rope, lora, self.slot_index)
        if index == len(self.blocks) - 1:
            entry_full, entry_packed = self._entry
            self._entry = None
            return restore_full_asym_slots(packed, entry_full, entry_packed, self.layout)
        return packed[:, None, None]

    def metadata(self):
        info = super().metadata()
        info.update({
            "kind": "fixed_spatial_full_asymmetric_oracle",
            "visual_compression": 0.75,
            "protected_slots": list(ACTION_SLOTS),
            "lowdim_slots": list(LOWDIM_SLOTS),
            "lowdim_grid": [self.layout.lowdim_grid, self.layout.lowdim_grid],
            "lowdim_tokens_per_slot": self.layout.lowdim_grid ** 2,
            "lowdim_restore": "entry_full_plus_expanded_region_delta",
            "lowdim_high_frequency_residual_retained": True,
            "action_tokens_preserved": self.layout.height * self.layout.width,
            "quality_preservation_claim": False,
        })
        return info
