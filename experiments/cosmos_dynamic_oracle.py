"""Request-adaptive sink and foreground protection for the nine-slot Cosmos DiT.

The first compressed-region entrance in each get_action request chooses a shared
CFG partition.  Subsequent denoising calls reuse that partition and its centroid
RoPE.  Selected patches are singletons; remaining patches are grouped in a
precomputed two-dimensional Morton traversal, in groups of 4/8 (or the last
smaller remainder).  This is an exact disjoint spatial partition, not an
assumption that a masked 2x2 cell always has a nonempty background group.

Scoring and partition construction are real work INSIDE the first policy call.
No GPU scalar is read by Python there.  diagnostics() explicitly copies small
score/index tensors to CPU and must only be used outside measured policy calls.
The action slot is never compressed.  No prior frozen adapter is modified.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from cosmos_oracle import FixedVisualOracle, SLOT_NAMES, _packed_block_forward
from cosmos_accuracy_oracle import AccuracyOracle, MassAttentionOp

VISUAL_SLOTS = (2, 3, 6, 7)


def morton_order(height=14, width=14):
    """CPU-only, deterministic compact spatial traversal of a rectangular grid."""
    def code(y, x):
        result = 0
        for bit in range(max(height, width).bit_length()):
            result |= ((x >> bit) & 1) << (2 * bit)
            result |= ((y >> bit) & 1) << (2 * bit + 1)
        return result
    return tuple(sorted(range(height * width), key=lambda i: code(i // width, i % width)))


def selected_group_sizes(topk, group_size, full=196):
    if type(topk) is not int or not 0 <= topk <= full:
        raise ValueError("topk must be an integer in [0,196]")
    if type(group_size) is not int or not 1 <= group_size <= full:
        raise ValueError("group_size must be a positive integer <=196")
    remaining = full - topk
    return (1,) * topk + (group_size,) * (remaining // group_size) + ((remaining % group_size,) if remaining % group_size else ())


def fixed_groups(count, *, phase=False):
    if phase:
        if count != 9:
            raise ValueError("phase grouping requires exactly nine tokens")
        return tuple(tuple(y * 14 + x for y in range(14) for x in range(14)
                           if (2 * y + 2 * x) % 9 == phase_id) for phase_id in range(9))
    choices = {1: (1, 1), 4: (2, 2), 16: (4, 4), 49: (7, 7), 98: (14, 7), 196: (14, 14)}
    if count not in choices:
        raise ValueError("unsupported fixed spatial token count")
    gh, gw = choices[count]
    rb, cb = tuple(i * 14 // gh for i in range(gh + 1)), tuple(i * 14 // gw for i in range(gw + 1))
    return tuple(tuple(y * 14 + x for y in range(rb[r], rb[r + 1])
                       for x in range(cb[c], cb[c + 1])) for r in range(gh) for c in range(gw))


@dataclass(frozen=True)
class DynamicLayout:
    slot_counts: tuple[int, ...]
    offsets: tuple[int, ...]
    slot_ids: tuple[int, ...]
    slot_masses: tuple[tuple[int, ...], ...]
    height: int = 14
    width: int = 14
    compression: float = .75

    @property
    def full_tokens(self): return 1764

    @property
    def packed_tokens(self): return self.offsets[-1]

    @property
    def key_masses(self): return tuple(m for masses in self.slot_masses for m in masses)


class SlotPartition:
    """GPU indices and CPU shape metadata; no device-value reads in pooling."""
    def __init__(self, permutation, sizes, *, selected=0, group_ids=None, identity=False):
        self.permutation, self.sizes, self.selected = permutation, tuple(sizes), selected
        self.group_ids = group_ids if group_ids is not None else torch.tensor(
            tuple(group for group, size in enumerate(sizes) for _ in range(size)),
            device=permutation.device, dtype=torch.long)
        self.expansion = torch.empty_like(permutation).scatter_(0, permutation, self.group_ids)
        runs, begin = [], 0
        for size in self.sizes:
            if runs and runs[-1][2] == size:
                a, count, old_size = runs[-1]
                runs[-1] = (a, count + 1, old_size)
            else:
                runs.append((begin, 1, size))
            begin += size
        self.runs = tuple(runs)
        self.identity = identity

    @classmethod
    def from_groups(cls, groups, device):
        order = tuple(i for members in groups for i in members)
        return cls(torch.tensor(order, device=device, dtype=torch.long), tuple(map(len, groups)),
            identity=len(groups) == 196 and order == tuple(range(196)))

    def pool(self, source):
        # source [B,196,D].  Singleton selection is exact in the input dtype.
        if self.identity:
            return source
        ordered = source.index_select(1, self.permutation)
        parts = []
        for begin, count, size in self.runs:
            part = ordered[:, begin:begin + count * size]
            parts.append(part if size == 1 else part.reshape(source.shape[0], count, size, source.shape[-1]).mean(2))
        return parts[0] if len(parts) == 1 else torch.cat(parts, 1)


def select_partition(scores, topk, group_size, morton_rank, group_ids=None):
    """Exactly fixed-size top-K plus spatial background, entirely on device."""
    sizes = selected_group_sizes(topk, group_size)
    if topk == 196:
        return SlotPartition(torch.arange(196, device=scores.device), sizes,
            selected=196, group_ids=group_ids, identity=True)
    chosen = scores.topk(topk, sorted=False).indices.sort().values if topk else torch.empty(0, device=scores.device, dtype=torch.long)
    ranks = morton_rank.clone()
    ranks.scatter_(0, chosen, morton_rank.index_select(0, chosen) + 196)
    background = ranks.argsort()[:196 - topk]
    return SlotPartition(torch.cat((chosen, background)), sizes, selected=topk, group_ids=group_ids)


def patch_scores(source, *, method, action=None, probe_dim=64):
    """Small score outputs only are FP32; BF16 hidden features stay BF16.

    action_attention is a parameter-free one-head action-query *probe*, using
    the first probe_dim hidden coordinates and RMS normalization. It is not
    advertised as the model's original projected/rotated TE attention weights.
    """
    if method == "l2":
        reduction_dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
        return torch.linalg.vector_norm(source, dim=-1, dtype=reduction_dtype).mean(0)
    if method == "variance":
        image = source.reshape(source.shape[0], 14, 14, source.shape[-1]).permute(0, 3, 1, 2)
        local = nn.functional.avg_pool2d(image, 3, stride=1, padding=1, count_include_pad=False)
        residual = image - local
        return residual.square().mean((0, 1)).reshape(196).to(torch.float32)
    if method == "cosine":
        average = source.mean(1, keepdim=True)
        dot = (source * average).mean(-1)
        denominator = (source.square().mean(-1) * average.square().mean(-1)).clamp_min(1e-12).sqrt()
        return (1 - dot / denominator).mean(0).to(torch.float32)
    if method == "action_attention":
        if action is None:
            raise ValueError("the action-query probe requires the action slot features")
        dimension = min(probe_dim, source.shape[-1])
        key, query = source[..., :dimension], action[..., :dimension].mean(1, keepdim=True)
        key = key / key.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        query = query / query.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return ((key * query).sum(-1) * (dimension ** -.5)).to(torch.float32).softmax(-1).mean(0)
    raise ValueError("unsupported patch scoring method")


def merge_dynamic_slots(x, partitions):
    return torch.cat([partitions[slot].pool(x[:, slot].reshape(x.shape[0], 196, x.shape[-1]))
                      for slot in range(9)], dim=1)


def restore_dynamic_slots(packed, entry_full, entry_packed, layout, partitions, preserve_current_residual=True):
    batch, _, channels = packed.shape
    parts = []
    for slot in range(9):
        begin, end = layout.offsets[slot:slot + 2]
        part = packed[:, begin:end]
        if layout.slot_counts[slot] == 196:
            restored = part.reshape(batch, 14, 14, channels)
        elif slot in (2, 3) and not preserve_current_residual:
            restored = part.index_select(1, partitions[slot].expansion).reshape(batch, 14, 14, channels)
        else:
            delta = part - entry_packed[:, begin:end]
            restored = entry_full[:, slot] + delta.index_select(1, partitions[slot].expansion).reshape(batch, 14, 14, channels)
        parts.append(restored.unsqueeze(1))
    return torch.cat(parts, 1)


class DynamicOracle(AccuracyOracle):
    def __init__(self, net, *, block_start=2, block_end=26, sink_topk=16, sink_group_size=8,
                 sink_score="l2", foreground_topk=49, background_group_size=8,
                 foreground_slots=(2, 3), foreground_score="variance", current_proprio_tokens=9,
                 future_proprio_tokens=1, value_tokens=1, fixed_visual_tokens=49,
                 attention_backend="native", mass_correction=False,
                 preserve_current_residual=True, probe_dim=64, denoise_steps=5,
                 triton_config=None, grid=(14, 14)):
        if tuple(grid) != (14, 14):
            raise ValueError("dynamic oracle requires the official 14x14 grid")
        FixedVisualOracle.__init__(self, net, compression=.75, block_start=block_start, block_end=block_end, grid=grid)
        if sink_score not in ("l2", "action_attention") or foreground_score not in ("variance", "cosine", "action_attention"):
            raise ValueError("unsupported sink/foreground scoring method")
        if attention_backend not in ("native", "dense_sdpa", "triton") or (attention_backend == "native" and mass_correction):
            raise ValueError("native attention has no proportional mass bias; choose dense_sdpa or triton")
        if type(probe_dim) is not int or probe_dim < 1 or type(denoise_steps) is not int or denoise_steps < 1:
            raise ValueError("positive probe_dim and denoise_steps are required")
        slots = tuple(foreground_slots)
        if len(set(slots)) != len(slots) or any(slot not in VISUAL_SLOTS for slot in slots):
            raise ValueError("foreground_slots must be distinct visual slots")
        if current_proprio_tokens not in (1, 4, 9, 16, 196) or future_proprio_tokens not in (1, 4, 9, 16, 196) or value_tokens not in (1, 4, 16, 196):
            raise ValueError("unsupported low-dimensional token count")
        if fixed_visual_tokens not in (49, 98, 196):
            raise ValueError("fixed_visual_tokens must be 49,98,196")
        self.sink_topk, self.sink_group_size, self.sink_score = sink_topk, sink_group_size, sink_score
        self.foreground_topk, self.background_group_size = foreground_topk, background_group_size
        self.foreground_slots, self.foreground_score = slots, foreground_score
        self.probe_dim, self.denoise_steps = probe_dim, denoise_steps
        self.preserve_current_residual, self.mass_correction = bool(preserve_current_residual), bool(mass_correction)
        self.attention_backend = attention_backend
        self.triton_config = None if triton_config is None else dict(triton_config)
        self._static_groups = {}
        sizes = []
        for slot in range(9):
            if slot == 0:
                mass = selected_group_sizes(sink_topk, sink_group_size)
            elif slot in slots:
                mass = selected_group_sizes(foreground_topk, background_group_size)
            else:
                count = {1: current_proprio_tokens, 4: 196, 5: future_proprio_tokens, 8: value_tokens}.get(slot, fixed_visual_tokens)
                groups = fixed_groups(count, phase=slot in (1, 5) and count == 9)
                self._static_groups[slot] = groups
                mass = tuple(map(len, groups))
            sizes.append(mass)
        counts = tuple(map(len, sizes))
        offsets = [0]
        for n in counts: offsets.append(offsets[-1] + n)
        self.layout = DynamicLayout(counts, tuple(offsets), tuple(s for s, n in enumerate(counts) for _ in range(n)), tuple(sizes))
        self.mass_op, self._attention_saved = None, []
        for block in self.blocks:
            attention = block.self_attn
            if not hasattr(attention, "attn_op") and attention_backend != "native":
                raise ValueError("replacement attention requires upstream attn_op")
            if hasattr(attention, "attn_op"):
                self._attention_saved.append((attention, attention.attn_op, "attn_op" in attention._modules,
                    attention.__dict__.get("attn_op"), "attn_op" in attention.__dict__))
        self._full_rope, self._morton_rank, self._static_partitions = None, None, None
        self._dynamic_group_ids = {}
        self._partitions, self._scores, self._diagnostic_tensors = None, {}, {}
        self._request_started = False
        self._net_calls = self._mapping_builds = self._mapping_reuses = 0

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed:
            raise RuntimeError("prepare before installing the adapter")
        if full_rope is None:
            full_rope = self.net.pos_embedder.generate_embeddings((1, 9, 14, 14, int(self.net.model_channels)), fps=fps)
        if full_rope.ndim != 4 or tuple(full_rope.shape[:3]) != (1764, 1, 1) or not full_rope.is_floating_point():
            raise ValueError("expected official floating-point [1764,1,1,head_dim] raw RoPE")
        self._full_rope = full_rope.detach().contiguous()
        # AccuracyOracle.prime_attention needs only this device, not dynamic coordinates.
        self.rope = self._full_rope
        rank = [0] * 196
        for position, original in enumerate(morton_order()): rank[original] = position
        self._morton_rank = torch.tensor(rank, device=full_rope.device, dtype=torch.long)
        self._static_partitions = {slot: SlotPartition.from_groups(groups, full_rope.device)
                                   for slot, groups in self._static_groups.items()}
        self._dynamic_group_ids = {slot: torch.tensor(tuple(group for group, size in enumerate(self.layout.slot_masses[slot])
            for _ in range(size)), device=full_rope.device, dtype=torch.long)
            for slot in (0,) + self.foreground_slots}
        self.slot_index = torch.tensor(self.layout.slot_ids, device=full_rope.device, dtype=torch.long)
        if self.attention_backend == "dense_sdpa":
            self.mass_op = MassAttentionOp(self.layout.key_masses, device=full_rope.device,
                backend="dense_sdpa", mass_correction=self.mass_correction)
        elif self.attention_backend == "triton":
            from cosmos_dynamic_attention import AttentionConfig, TritonMassAttentionOp
            log_s = torch.tensor(self.layout.key_masses, device=full_rope.device, dtype=torch.float32).log()
            if not self.mass_correction: log_s.zero_()
            self.mass_op = TritonMassAttentionOp(log_s, config=AttentionConfig(**self.triton_config) if self.triton_config is not None else AttentionConfig())
        self.prepared = True
        return self

    def begin_request(self):
        """Host state only. Call immediately before each timed get_action."""
        if self._entry is not None:
            raise RuntimeError("cannot reset a request inside the compressed block region")
        self._partitions, self._scores, self._diagnostic_tensors = None, {}, {}
        self._request_started = True
        self._net_calls = self._mapping_builds = self._mapping_reuses = 0
        return self

    reset_request = begin_request

    def _build_request_partition(self, x):
        action = x[:, 4].reshape(x.shape[0], 196, x.shape[-1])
        blank = x[:, 0].reshape(x.shape[0], 196, x.shape[-1])
        sink_scores = patch_scores(blank, method=self.sink_score, action=action, probe_dim=self.probe_dim)
        partitions = dict(self._static_partitions)
        partitions[0] = select_partition(sink_scores, self.sink_topk, self.sink_group_size,
            self._morton_rank, self._dynamic_group_ids[0])
        self._scores = {0: sink_scores.detach()}
        for slot in self.foreground_slots:
            scores = patch_scores(x[:, slot].reshape(x.shape[0], 196, x.shape[-1]),
                method=self.foreground_score, action=action, probe_dim=self.probe_dim)
            partitions[slot] = select_partition(scores, self.foreground_topk, self.background_group_size,
                self._morton_rank, self._dynamic_group_ids[slot])
            self._scores[slot] = scores.detach()
        self._partitions = tuple(partitions[slot] for slot in range(9))
        angles = self._full_rope[:, 0, 0].reshape(1, 9, 14, 14, -1)
        self.rope = merge_dynamic_slots(angles, self._partitions).reshape(self.layout.packed_tokens, 1, 1, -1).detach().contiguous()
        self._mapping_builds += 1

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled:
            return original(x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D, adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_per_block_pos_emb, kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None:
            raise ValueError("dynamic packed inference requires no extra position embedding or KV cache")
        if index == 0:
            if not self._request_started:
                raise RuntimeError("call begin_request() immediately before every get_action")
            if self._net_calls >= self.denoise_steps:
                raise RuntimeError("request exceeded denoise_steps; begin_request() is required for the next input")
            if x_B_T_H_W_D.shape[1:4] != (9, 14, 14) or emb_B_T_D.shape[1] not in (1, 9):
                raise ValueError("expected official nine-slot grid and one/nine AdaLN timesteps")
            if self._partitions is None:
                self._build_request_partition(x_B_T_H_W_D)
            else:
                self._mapping_reuses += 1
            self._net_calls += 1
            packed = merge_dynamic_slots(x_B_T_H_W_D, self._partitions)
            self._entry = (x_B_T_H_W_D, packed)
        else:
            packed = x_B_T_H_W_D[:, 0, 0]
        embedding = emb_B_T_D.expand(-1, 9, -1) if emb_B_T_D.shape[1] == 1 else emb_B_T_D
        lora = adaln_lora_B_T_3D
        if lora is not None and lora.shape[1] == 1:
            lora = lora.expand(-1, 9, -1)
        packed = _packed_block_forward(block, packed, embedding, crossattn_emb, self.rope, lora, self.slot_index)
        if index == len(self.blocks) - 1:
            entry_full, entry_packed = self._entry
            self._entry = None
            return restore_dynamic_slots(packed, entry_full, entry_packed, self.layout,
                self._partitions, self.preserve_current_residual)
        return packed[:, None, None]

    def request_counters(self):
        return dict(net_calls=self._net_calls, mapping_builds=self._mapping_builds,
                    mapping_reuses=self._mapping_reuses, expected_denoise_steps=self.denoise_steps,
                    mapping_shared_across_cfg_batch=True)

    def diagnostics(self):
        """Untimed CPU extraction. Norm share is not a full-attention mass claim."""
        if self._partitions is None:
            raise RuntimeError("run one request before extracting diagnostics")
        result = dict(request=self.request_counters(), slots={},
            score_scope="first compressed-region entrance, denoising step 0; average across CFG batch",
            attention_probe="parameter-free first hidden-coordinate RMS-normalized action-query probe; normalized only within target slot",
            original_model_attention_weights_recomputed=False)
        for slot, scores in self._scores.items():
            values = scores.detach().cpu().double()
            selected = self._partitions[slot].selected
            order = values.argsort(descending=True)
            nonnegative = values.clamp_min(0)
            denominator = float(nonnegative.sum())
            shares = {str(k): (float(nonnegative[order[:k]].sum()) / denominator if denominator else 0.) for k in (1, 4, 16, 32, 49)}
            partition = self._partitions[slot]
            result["slots"][str(slot)] = dict(name=SLOT_NAMES[slot], method=self.sink_score if slot == 0 else self.foreground_score,
                scores=values.tolist(), top_indices=order[:49].tolist(), nonnegative_score_share=shares,
                uniform_expected_score_share={str(k): k / 196 for k in (1, 4, 16, 32, 49)},
                concentration_vs_uniform={str(k): shares[str(k)] / (k / 196) for k in (1, 4, 16, 32, 49)},
                selected_topk=selected, singleton_original_indices=partition.permutation[:selected].detach().cpu().tolist(),
                group_sizes=list(partition.sizes), permutation=partition.permutation.detach().cpu().tolist(),
                expansion=partition.expansion.detach().cpu().tolist())
        return result

    def metadata(self):
        return dict(kind="request_adaptive_sink_foreground_asym_tome", oracle_kind="dynamic_sink_foreground",
            block_start=self.block_start, block_end_exclusive=self.block_end, compressed_blocks=len(self.blocks),
            grid=[9, 14, 14], slot_semantics=list(SLOT_NAMES), tokens_before=1764,
            tokens_inside_region=self.layout.packed_tokens, slot_counts_inside_region=list(self.layout.slot_counts),
            slot_group_masses=[list(x) for x in self.layout.slot_masses], action_slot_compressed=False,
            sink_topk=self.sink_topk, sink_group_size=self.sink_group_size, sink_score=self.sink_score,
            foreground_topk=self.foreground_topk, foreground_slots=list(self.foreground_slots),
            foreground_score=self.foreground_score, background_group_size=self.background_group_size,
            group_partition="top-K exact singleton protection plus nonempty fixed-size spatial Morton-order background groups; final remainder exact",
            mask_mapping_computation="inside first get_action denoising-step-0 region entry; reused next steps",
            rope="group mean of affine raw angles at exact dynamic group centroids; cached once per request",
            mapping_shared_across_cfg_batch=True, expected_denoise_steps=self.denoise_steps,
            merge_count_per_net_call=1, region_restore_count_per_net_call=1,
            current_high_frequency_residual_retained=self.preserve_current_residual,
            current_restore="entry_residual_plus_expanded_region_delta" if self.preserve_current_residual else "irreversible_background_mean_then_expanded_absolute",
            attention_backend=self.attention_backend, proportional_attention_bias=self.mass_correction,
            triton_config=self.triton_config,
            proportional_bias="log exact represented key-token count" if self.mass_correction else None,
            key_masses_static_across_requests=True, dense_n_by_n_mask_constructed=False,
            diagnostic_hooks=0, original_model_qk_recomputation=False,
            light_action_probe=self.sink_score == "action_attention" or self.foreground_score == "action_attention",
            scoring_cost_zero_claim=False, quality_preservation_claim=False)


def make_dynamic_oracle(net, config):
    options = dict(config)
    kind = options.pop("oracle_kind", "dynamic_sink_foreground")
    if kind != "dynamic_sink_foreground":
        from cosmos_protected_oracle import make_protected_oracle
        return make_protected_oracle(net, config)
    return DynamicOracle(net, **options)
