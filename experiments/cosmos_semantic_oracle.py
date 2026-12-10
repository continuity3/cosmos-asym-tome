"""Phase-preserving proprio grouping for the official Cosmos LIBERO carrier.

The nine proprio values repeat over flattened [16,28,28] latent elements.
After 2x2 patchification, patches with (2*y+2*x)%9 have identical raw clean
proprio vectors. Spatial pooling mixes these phases; this ablation keeps nine
distinct phases. It does not assume noisy/generated or prefix-hidden features
remain identical, and it makes no task-quality preservation claim.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from cosmos_accuracy_oracle import (
    AccuracyLayout, AccuracyOracle, MassAttentionOp, _pool_slot,
)
from cosmos_oracle import _packed_block_forward
from cosmos_accuracy_oracle import restore_accuracy_slots


@dataclass(frozen=True)
class PhaseAwareLayout(AccuracyLayout):
    phase_slots: tuple[int, ...]
    phase_members: tuple[tuple[tuple[int, ...], ...], ...]

    @classmethod
    def build(cls, slot_tokens=None, grid=(14, 14), phase_slots=None):
        if tuple(grid) != (14, 14):
            raise ValueError("phase9 derivation requires the official 14x14 token / 28x28 latent grid")
        if slot_tokens is None:
            chosen = (1, 5) if phase_slots is None else tuple(phase_slots)
            counts = [1, 196, 49, 49, 196, 196, 49, 49, 1]
            for slot in chosen:
                counts[slot] = 9
        elif isinstance(slot_tokens, dict):
            if set(slot_tokens) not in (set(range(9)), {str(i) for i in range(9)}):
                raise ValueError("specify all nine slot counts without aliases")
            counts = [slot_tokens[i] if i in slot_tokens else slot_tokens[str(i)] for i in range(9)]
        else:
            counts = list(slot_tokens)
        if len(counts) != 9:
            raise ValueError("nine slot counts are required")
        if any(type(count) is not int or count <= 0 for count in counts):
            raise ValueError("slot counts must be positive integers")
        derived = tuple(slot for slot in (1, 5) if counts[slot] == 9)
        if phase_slots is not None:
            explicit = tuple(phase_slots)
            if len(set(explicit)) != len(explicit) or any(slot not in (1, 5) for slot in explicit) or set(explicit) != set(derived):
                raise ValueError("phase_slots must match exactly the proprio slots with nine tokens")
        base_counts = [196 if slot in derived else n for slot, n in enumerate(counts)]
        base = AccuracyLayout.build(base_counts, grid)
        grids, rows, cols = list(base.group_grids), list(base.row_bounds), list(base.col_bounds)
        masses, expansion = list(base.slot_masses), list(base.slot_expansion)
        members = [()] * 9
        for slot in derived:
            groups = tuple(tuple(y * 14 + x for y in range(14) for x in range(14)
                                 if (2 * y + 2 * x) % 9 == phase) for phase in range(9))
            members[slot] = groups
            masses[slot] = tuple(len(group) for group in groups)
            expansion[slot] = tuple((2 * y + 2 * x) % 9 for y in range(14) for x in range(14))
            grids[slot], rows[slot], cols[slot] = (1, 9), (), ()
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        ids = tuple(slot for slot, count in enumerate(counts) for _ in range(count))
        return cls(14, 14, base.compression, tuple(counts), tuple(offsets), ids,
            tuple(grids), tuple(rows), tuple(cols), tuple(masses), tuple(expansion),
            derived, tuple(members))


def merge_semantic_slots(x, layout, member_indices):
    batch, _, _, _, channels = x.shape
    parts = []
    for slot in range(9):
        if slot in layout.phase_slots:
            flat = x[:, slot].reshape(batch, 196, channels)
            part = torch.stack([flat.index_select(1, index).mean(dim=1)
                                for index in member_indices[slot]], dim=1)
        else:
            part = _pool_slot(x[:, slot], layout, slot)
        parts.append(part)
    return torch.cat(parts, dim=1)


def semantic_centroid_rope(full_rope, layout, member_indices):
    if full_rope.ndim != 4 or full_rope.shape[:3] != (1764, 1, 1) or not full_rope.is_floating_point():
        raise ValueError("expected official floating-point [1764,1,1,head_dim] raw RoPE")
    source = full_rope[:, 0, 0].reshape(1, 9, 14, 14, -1)
    return merge_semantic_slots(source, layout, member_indices).reshape(
        layout.packed_tokens, 1, 1, -1).detach().contiguous()


class PhaseAwareOracle(AccuracyOracle):
    def __init__(self, net, slot_tokens=None, block_start=2, block_end=26,
                 preserve_current_residual=False, mass_correction=False,
                 attention_backend="native", grid=(14, 14), phase_slots=None):
        layout = PhaseAwareLayout.build(slot_tokens, grid, phase_slots)
        base_counts = [196 if slot in layout.phase_slots else n
                       for slot, n in enumerate(layout.slot_counts)]
        super().__init__(net, base_counts, block_start, block_end, preserve_current_residual,
                         mass_correction, attention_backend, grid)
        self.layout = layout
        self.member_indices = None

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed:
            raise RuntimeError("prepare before installing the adapter")
        if full_rope is None:
            full_rope = self.net.pos_embedder.generate_embeddings(
                (1, 9, 14, 14, int(self.net.model_channels)), fps=fps)
        self.member_indices = tuple(tuple(torch.tensor(group, device=full_rope.device,
            dtype=torch.long) for group in groups) for groups in self.layout.phase_members)
        self.rope = semantic_centroid_rope(full_rope, self.layout, self.member_indices)
        self.slot_index = torch.tensor(self.layout.slot_ids, device=self.rope.device, dtype=torch.long)
        self.expansion_indices = tuple(torch.tensor(index, device=self.rope.device,
            dtype=torch.long) for index in self.layout.slot_expansion)
        if self.attention_backend != "native":
            self.mass_op = MassAttentionOp(self.layout.key_masses, device=self.rope.device,
                backend=self.attention_backend, mass_correction=self.mass_correction)
        self.prepared = True
        return self

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled:
            return original(x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_per_block_pos_emb, kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None:
            raise ValueError("phase-aware packed inference requires no extra position embedding or KV cache")
        if index == 0:
            if x_B_T_H_W_D.shape[1:4] != (9, 14, 14) or emb_B_T_D.shape[1] not in (1, 9):
                raise ValueError("expected official nine-slot grid and one/nine AdaLN timesteps")
            packed = merge_semantic_slots(x_B_T_H_W_D, self.layout, self.member_indices)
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
            return restore_accuracy_slots(packed, entry_full, entry_packed, self.layout,
                self.expansion_indices, self.preserve_current_residual)
        return packed[:, None, None]

    def metadata(self):
        info = super().metadata()
        info.update(kind="phase_aware_proprio_accuracy_oracle", oracle_kind="phase_aware",
            phase_slots=list(self.layout.phase_slots), phase_formula="(2*y+2*x)%9",
            proprio_dim=9, latent_grid=[16, 28, 28], token_patch_grid=[14, 14],
            phase_members={str(slot): [list(group) for group in self.layout.phase_members[slot]]
                           for slot in self.layout.phase_slots},
            group_partition="phase9 disjoint members for selected proprio slots; exact original fixed partitions elsewhere",
            phase_entry_residual_retained=True,
            clean_carrier_same_phase_identity="raw nine-vector injection before spatially varying prefix/RoPE/noise; no hidden-state identity claim")
        return info


def make_accuracy_oracle(net, config):
    options = dict(config)
    kind = options.pop("oracle_kind", None)
    if kind in (None, "accuracy"):
        return AccuracyOracle(net, **options)
    if kind == "phase_aware":
        return PhaseAwareOracle(net, **options)
    raise ValueError("unsupported oracle_kind")
