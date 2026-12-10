"""Protected-blank spatial recovery without changing earlier frozen adapters.

The blank slot is a spatial hidden-state carrier, not an assumed constant.
This extension permits half/quarter spatial partitions for nonvisual slots,
optionally retaining the exact nine proprio coding phases. It preserves the
original attention backend unless explicit accuracy-reference bias is chosen.
"""
from __future__ import annotations

from dataclasses import dataclass

from cosmos_semantic_oracle import PhaseAwareLayout, PhaseAwareOracle
from cosmos_semantic_oracle import make_accuracy_oracle as _legacy_factory


@dataclass(frozen=True)
class ProtectedLayout(PhaseAwareLayout):
    @classmethod
    def build(cls, slot_tokens=None, grid=(14, 14), phase_slots=None):
        if slot_tokens is None:
            counts = [49, 196, 49, 49, 196, 1, 49, 49, 1]
        elif isinstance(slot_tokens, dict):
            if set(slot_tokens) not in (set(range(9)), {str(i) for i in range(9)}):
                raise ValueError("specify all nine slot counts without aliases")
            counts = [slot_tokens[i] if i in slot_tokens else slot_tokens[str(i)] for i in range(9)]
        else:
            counts = list(slot_tokens)
        if len(counts) != 9 or any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("nine positive integer slot counts are required")
        extra = tuple(slot for slot in (0, 1, 5, 8) if counts[slot] in (49, 98))
        base_counts = [196 if slot in extra else n for slot, n in enumerate(counts)]
        base = PhaseAwareLayout.build(base_counts, grid, phase_slots)
        grids, rows, cols = list(base.group_grids), list(base.row_bounds), list(base.col_bounds)
        masses, expansion = list(base.slot_masses), list(base.slot_expansion)
        for slot in extra:
            gh, gw = (14, 7) if counts[slot] == 98 else (7, 7)
            rb = tuple(i * 14 // gh for i in range(gh + 1))
            cb = tuple(i * 14 // gw for i in range(gw + 1))
            groups = tuple(tuple(y * 14 + x for y in range(rb[r], rb[r + 1])
                           for x in range(cb[c], cb[c + 1]))
                           for r in range(gh) for c in range(gw))
            index = [None] * 196
            for group_id, members in enumerate(groups):
                for member in members:
                    index[member] = group_id
            grids[slot], rows[slot], cols[slot] = (gh, gw), rb, cb
            masses[slot], expansion[slot] = tuple(map(len, groups)), tuple(index)
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        ids = tuple(slot for slot, count in enumerate(counts) for _ in range(count))
        return cls(14, 14, base.compression, tuple(counts), tuple(offsets), ids,
            tuple(grids), tuple(rows), tuple(cols), tuple(masses), tuple(expansion),
            base.phase_slots, base.phase_members)


class ProtectedOracle(PhaseAwareOracle):
    def __init__(self, net, slot_tokens=None, block_start=2, block_end=26,
                 preserve_current_residual=False, mass_correction=False,
                 attention_backend="native", grid=(14, 14), phase_slots=None):
        layout = ProtectedLayout.build(slot_tokens, grid, phase_slots)
        base_counts = [196 if slot in (0, 1, 5, 8) and n in (49, 98) else n
                       for slot, n in enumerate(layout.slot_counts)]
        super().__init__(net, base_counts, block_start, block_end, preserve_current_residual,
            mass_correction, attention_backend, grid, phase_slots)
        self.layout = layout

    def metadata(self):
        info = super().metadata()
        info.update(kind="protected_blank_spatial_accuracy_oracle", oracle_kind="protected_spatial",
            nonvisual_spatial_token_options=[1, 4, 16, 49, 98, 196],
            proprio_phase_token_option=9,
            blank_is_assumed_constant=False,
            group_partition="disjoint rectangular spatial bins; optional exact nine proprio coding phases",
            original_frozen_adapters_unchanged=True)
        return info


def make_protected_oracle(net, config):
    options = dict(config)
    kind = options.pop("oracle_kind", None)
    if kind == "protected_spatial":
        return ProtectedOracle(net, **options)
    return _legacy_factory(net, config)


make_accuracy_oracle = make_protected_oracle
