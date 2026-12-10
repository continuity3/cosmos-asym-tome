"""Accuracy-recovery ablations for Cosmos Policy's nine-slot packed DiT.

The existing measurement cores are untouched. This adapter permits per-slot
fixed spatial grouping, exact disjoint uneven 4x4 low-dimensional groups,
optional current-observation residual retention, and proportional key-mass bias.
The dense SDPA bias path is an accuracy-first reference and is explicitly NOT
claimed to preserve the prior no-mask fused backend or its latency evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from cosmos_oracle import FixedVisualOracle, SLOT_NAMES, _packed_block_forward

VISUAL_SLOTS = (2, 3, 6, 7)
CURRENT_SLOTS = (2, 3)
LOWDIM_SLOTS = (0, 1, 5, 8)
DEFAULT_SLOT_TOKENS = (1, 1, 49, 49, 196, 1, 49, 49, 1)


@dataclass(frozen=True)
class AccuracyLayout:
    height: int
    width: int
    compression: float
    slot_counts: tuple[int, ...]
    offsets: tuple[int, ...]
    slot_ids: tuple[int, ...]
    group_grids: tuple[tuple[int, int], ...]
    row_bounds: tuple[tuple[int, ...], ...]
    col_bounds: tuple[tuple[int, ...], ...]
    slot_masses: tuple[tuple[int, ...], ...]
    slot_expansion: tuple[tuple[int, ...], ...]

    @classmethod
    def build(cls, slot_tokens=None, grid=(14, 14)):
        height, width = map(int, grid)
        if height < 1 or width < 1 or height % 2 or width % 2:
            raise ValueError("even positive spatial dimensions are required")
        full = height * width
        if slot_tokens is None:
            if (height, width) != (14, 14):
                raise ValueError("provide explicit slot_tokens for a fixture grid")
            counts = DEFAULT_SLOT_TOKENS
        elif isinstance(slot_tokens, dict):
            if set(slot_tokens) not in (set(range(9)), {str(i) for i in range(9)}):
                raise ValueError("slot_tokens must specify all nine slots without aliases")
            counts = tuple(slot_tokens[i] if i in slot_tokens else slot_tokens[str(i)] for i in range(9))
        else:
            counts = tuple(slot_tokens)
        if len(counts) != 9 or any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("slot token counts must be nine positive integers")
        if counts[4] != full:
            raise ValueError("the action slot must retain every original token")
        grids, rows, cols, masses, expansions = [], [], [], [], []
        for slot, count in enumerate(counts):
            if slot in VISUAL_SLOTS:
                choices = {full: (height, width), full // 2: (height, width // 2),
                           full // 4: (height // 2, width // 2)}
                if count not in choices:
                    raise ValueError("visual counts must retain all, half, or quarter tokens")
                gh, gw = choices[count]
            elif slot in LOWDIM_SLOTS:
                if count == full:
                    gh, gw = height, width
                elif count in (1, 4, 16) and int(math.sqrt(count)) <= min(height, width):
                    gh = gw = int(math.sqrt(count))
                else:
                    raise ValueError("low-dimensional counts must be 1, 4, 16 or full")
            else:
                gh, gw = height, width
            # Unlike adaptive_avg_pool2d, these partitions never overlap.
            rb = tuple(i * height // gh for i in range(gh + 1))
            cb = tuple(i * width // gw for i in range(gw + 1))
            mass = tuple((rb[r + 1] - rb[r]) * (cb[c + 1] - cb[c])
                         for r in range(gh) for c in range(gw))
            expansion = [None] * full
            for r in range(gh):
                for c in range(gw):
                    for y in range(rb[r], rb[r + 1]):
                        for x in range(cb[c], cb[c + 1]):
                            expansion[y * width + x] = r * gw + c
            if len(mass) != count or sum(mass) != full or any(x is None for x in expansion):
                raise ValueError("groups must form an exact spatial partition")
            grids.append((gh, gw)); rows.append(rb); cols.append(cb)
            masses.append(mass); expansions.append(tuple(expansion))
        offsets = [0]
        for n in counts:
            offsets.append(offsets[-1] + n)
        ids = tuple(slot for slot, n in enumerate(counts) for _ in range(n))
        return cls(height, width, 1 - counts[3] / full, counts, tuple(offsets), ids,
                   tuple(grids), tuple(rows), tuple(cols), tuple(masses), tuple(expansions))

    @property
    def full_tokens(self):
        return 9 * self.height * self.width

    @property
    def packed_tokens(self):
        return self.offsets[-1]

    @property
    def key_masses(self):
        return tuple(m for group in self.slot_masses for m in group)


def _pool_slot(x, layout, slot):
    batch, height, width, channels = x.shape
    gh, gw = layout.group_grids[slot]
    if (gh, gw) == (height, width):
        return x.reshape(batch, -1, channels)
    if height % gh == 0 and width % gw == 0:
        return x.reshape(batch, gh, height // gh, gw, width // gw, channels).mean(
            dim=(2, 4)).reshape(batch, gh * gw, channels)
    rb, cb = layout.row_bounds[slot], layout.col_bounds[slot]
    return torch.stack([x[:, rb[r]:rb[r + 1], cb[c]:cb[c + 1]].mean(dim=(1, 2))
                        for r in range(gh) for c in range(gw)], dim=1)


def merge_accuracy_slots(x, layout):
    return torch.cat([_pool_slot(x[:, slot], layout, slot) for slot in range(9)], dim=1)


def restore_accuracy_slots(packed, entry_full, entry_packed, layout, expansion_indices,
                           preserve_current_residual):
    batch, _, channels = packed.shape
    parts = []
    for slot in range(9):
        begin, end = layout.offsets[slot:slot + 2]
        part = packed[:, begin:end]
        if layout.slot_counts[slot] == layout.height * layout.width:
            result = part.reshape(batch, layout.height, layout.width, channels)
        elif slot in CURRENT_SLOTS and not preserve_current_residual:
            result = part.index_select(1, expansion_indices[slot]).reshape(
                batch, layout.height, layout.width, channels)
        else:
            delta = part - entry_packed[:, begin:end]
            result = entry_full[:, slot] + delta.index_select(1, expansion_indices[slot]).reshape(
                batch, layout.height, layout.width, channels)
        parts.append(result.unsqueeze(1))
    return torch.cat(parts, dim=1)


def accuracy_centroid_rope(full_rope, layout):
    if full_rope.ndim != 4 or full_rope.shape[:3] != (layout.full_tokens, 1, 1):
        raise ValueError("expected official [9*H*W,1,1,head_dim] raw RoPE angles")
    if not full_rope.is_floating_point():
        raise ValueError("RoPE angles must be floating point")
    source = full_rope[:, 0, 0].reshape(1, 9, layout.height, layout.width, -1)
    return merge_accuracy_slots(source, layout).reshape(layout.packed_tokens, 1, 1, -1).detach().contiguous()


class MassAttentionOp(nn.Module):
    """Original [B,S,H,D] input / flattened [B,S,H*D] output contract.

The precomputed key-only bias is broadcast [1,1,1,S], not an allocated S-by-S
tensor. Dense SDPA may change fused dispatch and is labelled accuracy-first.
"""
    def __init__(self, key_masses, *, device, backend="dense_sdpa", mass_correction=True):
        super().__init__()
        if backend not in ("dense_sdpa", "flex"):
            raise ValueError("unsupported replacement attention backend")
        self.backend, self.mass_correction = backend, bool(mass_correction)
        self.tokens = len(key_masses)
        self.register_buffer("log_mass", torch.tensor(key_masses, device=device,
            dtype=torch.float32).log(), persistent=False)
        # cuDNN SDPA can require additive bias to match the QKV dtype. Cache
        # every supported variant now; the timed forward never casts features
        # or bias. FP32 log_mass remains the score_mod source for FlexAttention.
        self.register_buffer("log_mass_bf16", self.log_mass.to(torch.bfloat16), persistent=False)
        self.register_buffer("log_mass_fp16", self.log_mass.to(torch.float16), persistent=False)
        self.register_buffer("log_mass_fp64", torch.tensor(key_masses, device=device,
            dtype=torch.float64).log(), persistent=False)
        self._bias_names = {torch.bfloat16: "log_mass_bf16", torch.float16: "log_mass_fp16",
                            torch.float32: "log_mass", torch.float64: "log_mass_fp64"}
        self._compiled_flex = None
        if backend == "flex":
            self._prepare_flex()

    def _prepare_flex(self):
        from torch.nn.attention.flex_attention import flex_attention
        log_mass = self.log_mass
        if self.mass_correction:
            def score_mod(score, batch, head, query_index, key_index):
                return score + log_mass[key_index]
        else:
            def score_mod(score, batch, head, query_index, key_index):
                return score
        def attention(q, k, v):
            return flex_attention(q, k, v, score_mod=score_mod)
        self._compiled_flex = torch.compile(attention, fullgraph=True, dynamic=False)

    def forward(self, q, k, v):
        if q.ndim != 4 or k.shape != v.shape or q.shape[1] != self.tokens or k.shape[1] != self.tokens:
            raise ValueError("mass attention requires the prepared self-attention layout")
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if self.backend == "dense_sdpa":
            bias = getattr(self, self._bias_names[q.dtype])[None, None, None, :] if self.mass_correction else None
            result = nn.functional.scaled_dot_product_attention(qh, kh, vh,
                attn_mask=bias, dropout_p=0., is_causal=False)
        else:
            result = self._compiled_flex(qh, kh, vh)
        return result.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)

    def set_context_parallel_group(self, *args, **kwargs):
        if args and args[0] is not None:
            raise ValueError("mass attention is validated only for single-rank inference")


class AccuracyOracle(FixedVisualOracle):
    def __init__(self, net, slot_tokens=None, block_start=2, block_end=26,
                 preserve_current_residual=False, mass_correction=False,
                 attention_backend="native", grid=(14, 14)):
        super().__init__(net, compression=.75, block_start=block_start,
                         block_end=block_end, grid=grid)
        self.layout = AccuracyLayout.build(slot_tokens, grid)
        if attention_backend not in ("native", "dense_sdpa", "flex"):
            raise ValueError("attention_backend must be native, dense_sdpa or flex")
        if attention_backend == "native" and mass_correction:
            raise ValueError("native no-mask attention cannot implement proportional mass bias")
        self.preserve_current_residual = bool(preserve_current_residual)
        self.mass_correction, self.attention_backend = bool(mass_correction), attention_backend
        self.expansion_indices = None
        self.mass_op = None
        self._attention_saved = []
        for block in self.blocks:
            attention = block.self_attn
            if not hasattr(attention, "attn_op") and attention_backend != "native":
                raise ValueError("attention must expose the inspected upstream attn_op contract")
            if hasattr(attention, "attn_op"):
                self._attention_saved.append((attention, getattr(attention, "attn_op"),
                    "attn_op" in attention._modules, attention.__dict__.get("attn_op"),
                    "attn_op" in attention.__dict__))

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed:
            raise RuntimeError("prepare before installing the adapter")
        if full_rope is None:
            full_rope = self.net.pos_embedder.generate_embeddings((1, 9, self.layout.height,
                self.layout.width, int(self.net.model_channels)), fps=fps)
        self.rope = accuracy_centroid_rope(full_rope, self.layout)
        self.slot_index = torch.tensor(self.layout.slot_ids, device=self.rope.device, dtype=torch.long)
        self.expansion_indices = tuple(torch.tensor(index, device=self.rope.device,
            dtype=torch.long) for index in self.layout.slot_expansion)
        if self.attention_backend != "native":
            self.mass_op = MassAttentionOp(self.layout.key_masses, device=self.rope.device,
                backend=self.attention_backend, mass_correction=self.mass_correction)
        self.prepared = True
        return self

    def prime_attention(self, *, batch_size=1, dtype=torch.bfloat16):
        """Explicitly compile/warm replacement attention outside policy timing."""
        if not self.prepared or self.installed:
            raise RuntimeError("prime after prepare and before installing the adapter")
        if self.mass_op is None:
            return self
        attention = self.blocks[0].self_attn
        shape = (batch_size, self.layout.packed_tokens, attention.n_heads, attention.head_dim)
        with torch.inference_mode():
            q = torch.zeros(shape, device=self.rope.device, dtype=dtype)
            self.mass_op(q, q, q)
            if q.is_cuda:
                torch.cuda.synchronize(q.device)
        return self

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled:
            return original(x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_per_block_pos_emb, kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None:
            raise ValueError("packed ablation requires no extra position embedding or KV cache")
        if index == 0:
            if x_B_T_H_W_D.shape[1:4] != (9, self.layout.height, self.layout.width):
                raise ValueError("expected the validated full nine-slot grid")
            if emb_B_T_D.shape[1] not in (1, 9):
                raise ValueError("expected one or nine AdaLN timesteps")
            packed = merge_accuracy_slots(x_B_T_H_W_D, self.layout)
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

    def install(self):
        if self.installed:
            return self
        if self.mass_op is not None and not self.enabled:
            raise RuntimeError("use the uninstalled native model for a disabled mass-attention arm")
        for attention, original, *_ in self._attention_saved:
            if getattr(attention, "attn_op") is not original:
                raise RuntimeError("another attention adapter is installed")
        super().install()
        if self.mass_op is not None:
            try:
                for attention, *_ in self._attention_saved:
                    attention.attn_op = self.mass_op
            except BaseException:
                self.close()
                raise
        return self

    def close(self):
        if self.installed and self.mass_op is not None:
            for attention, original, had_module, local, had_local in self._attention_saved:
                current = getattr(attention, "attn_op")
                if current is not self.mass_op and current is not original:
                    raise RuntimeError("another adapter replaced proportional attention")
                attention._modules.pop("attn_op", None)
                attention.__dict__.pop("attn_op", None)
                if had_module:
                    attention._modules["attn_op"] = original
                elif had_local:
                    attention.__dict__["attn_op"] = local
        super().close()

    def set_enabled(self, enabled):
        if self.installed and self.mass_op is not None and not enabled:
            raise RuntimeError("close mass attention before disabling the packed adapter")
        super().set_enabled(enabled)

    def metadata(self):
        return dict(kind="accuracy_recovery_fixed_spatial_oracle", block_start=self.block_start,
            block_end_exclusive=self.block_end, compressed_blocks=len(self.blocks),
            grid=[9, self.layout.height, self.layout.width], slot_semantics=list(SLOT_NAMES),
            slot_counts_inside_region=list(self.layout.slot_counts), action_slot=4,
            action_slot_compressed=False, tokens_before=self.layout.full_tokens,
            tokens_inside_region=self.layout.packed_tokens,
            full_sequence_token_reduction=1 - self.layout.packed_tokens / self.layout.full_tokens,
            group_grids=[list(g) for g in self.layout.group_grids],
            slot_group_masses=[list(m) for m in self.layout.slot_masses],
            slot_row_bounds=[list(x) for x in self.layout.row_bounds],
            slot_col_bounds=[list(x) for x in self.layout.col_bounds],
            group_partition="disjoint floor-boundary rectangular groups, no overlap",
            merge_count_per_net_call=1, region_restore_count_per_net_call=1,
            current_high_frequency_residual_retained=self.preserve_current_residual,
            current_restore="entry_residual_plus_expanded_region_delta" if self.preserve_current_residual else "irreversible_mean_then_repeat",
            other_compressed_restore="entry_residual_plus_expanded_region_delta",
            rope="cached mean of affine raw angles at each exact group centroid",
            attention_backend=self.attention_backend, proportional_attention_bias=self.mass_correction,
            mass_bias="log(actual group key mass)" if self.mass_correction else None,
            dense_bias_shape=[1, 1, 1, self.layout.packed_tokens] if self.attention_backend == "dense_sdpa" and self.mass_correction else None,
            dense_bias_dtype="precomputed cache matching query dtype" if self.attention_backend == "dense_sdpa" and self.mass_correction else None,
            original_no_mask_backend_preserved=self.attention_backend == "native",
            flex_compilation_is_lazy_until_prime_or_first_call=self.attention_backend == "flex",
            diagnostic_hooks=0, qk_recomputation=False, quality_preservation_claim=False)
