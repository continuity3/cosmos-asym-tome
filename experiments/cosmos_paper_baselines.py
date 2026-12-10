"""Predeclared, near-budget paper baselines; all earlier adapters stay frozen.

Uniform Fixed Merging uses the same 77-cell geometric Voronoi partition in
every semantic slot (693 positions). It does not protect blank or action, use
features to route tokens, or retain a semantic foreground mask. It restores
each slot with its entrance residual plus the expanded compressed-region delta.

Hard Drop uses the exact 697-position Ours layout. The two current visual slots
reuse Ours' Step0 variance-ranked 49 singletons and 49 local-cell placeholders;
the future visual slots have 49 fixed representatives. Visual features are
gathered, never averaged. Active visual keys have mass one and empty keys zero.
ALL visual slots are restored by nearest retained-patch fill, without entrance
residuals. Nonvisual aggregation/residual handling stays explicit and unchanged.
Thus this is a declared pruning baseline, not a perfect one-factor causal
control for averaging: visual residual and fill policies differ from Ours too.
"""
from __future__ import annotations

import torch

from cosmos_dynamic_oracle import (DynamicLayout, DynamicOracle, SlotPartition,
    merge_dynamic_slots, fixed_groups)
from cosmos_spatial_dynamic_oracle import (SpatialDynamicOracle, LocalPartition,
    make_spatial_dynamic_oracle)
from cosmos_oracle import _packed_block_forward, SLOT_NAMES


VISUAL_SLOTS = (2, 3, 6, 7)
OURS_SLOT_COUNTS = (196, 9, 98, 98, 196, 1, 49, 49, 1)
OURS_TOKENS = sum(OURS_SLOT_COUNTS)


def uniform_voronoi_groups(tokens_per_slot=77):
    """Feature-independent 7x11 representative lattice, row-major ties.

    Representatives are original patch coordinates evenly spanning [0,13] on
    each axis. Every original patch is assigned to its nearest representative
    by integer squared Euclidean distance; ties choose the earlier row-major
    representative. Every representative owns itself, so all 77 bins are live.
    """
    if type(tokens_per_slot) is not int or tokens_per_slot != 77:
        raise ValueError("the preregistered Uniform baseline has 77 tokens per slot")
    def axis(count):
        return tuple((index*13+(count-1)//2)//(count-1) for index in range(count))
    representatives = tuple(y*14+x for y in axis(7) for x in axis(11))
    groups = [[] for _ in representatives]
    for patch in range(196):
        nearest = min(range(len(representatives)), key=lambda index:
            ((patch//14-representatives[index]//14)**2+
             (patch%14-representatives[index]%14)**2, index))
        groups[nearest].append(patch)
    return tuple(tuple(group) for group in groups), representatives


def _layout(groups_by_slot):
    counts=tuple(len(groups) for groups in groups_by_slot);offsets=[0]
    for count in counts:offsets.append(offsets[-1]+count)
    return DynamicLayout(counts,tuple(offsets),
        tuple(slot for slot,count in enumerate(counts) for _ in range(count)),
        tuple(tuple(map(len,groups)) for groups in groups_by_slot))


class UniformFixedOracle(DynamicOracle):
    """Fixed geometric mean merging with identical treatment of all nine slots."""
    def __init__(self,net,*,uniform_tokens_per_slot=77,block_start=2,block_end=26,
                 attention_backend="triton",mass_correction=True,denoise_steps=5,
                 triton_config=None):
        if attention_backend not in ("dense_sdpa","triton") or mass_correction is not True:
            raise ValueError("the Uniform baseline uses proportional attention with the shared backend")
        groups,self.uniform_representatives=uniform_voronoi_groups(uniform_tokens_per_slot)
        super().__init__(net,block_start=block_start,block_end=block_end,
            sink_topk=196,foreground_slots=(),current_proprio_tokens=196,
            future_proprio_tokens=196,value_tokens=196,fixed_visual_tokens=196,
            attention_backend=attention_backend,mass_correction=True,
            preserve_current_residual=True,denoise_steps=denoise_steps,
            triton_config=triton_config)
        self.uniform_groups=groups
        self._static_groups={slot:groups for slot in range(9)}
        self.layout=_layout(tuple(groups for _ in range(9)))
        self._uniform_rope=None

    def prepare(self,*,full_rope=None,fps=None):
        super().prepare(full_rope=full_rope,fps=fps)
        partitions=tuple(self._static_partitions[slot] for slot in range(9))
        angles=self._full_rope[:,0,0].reshape(1,9,14,14,-1)
        self._uniform_rope=merge_dynamic_slots(angles,partitions).reshape(
            self.layout.packed_tokens,1,1,-1).detach().contiguous()
        self.rope=self._uniform_rope
        return self

    def _build_request_partition(self,x):
        # All routing/centroids are fixed and prepared outside policy timing.
        self._partitions=tuple(self._static_partitions[slot] for slot in range(9))
        self.rope=self._uniform_rope
        self._mapping_builds+=1

    def diagnostics(self):
        return dict(request=self.request_counters(),dynamic_scoring=False,
            partition_same_in_all_nine_slots=True,
            representative_original_indices=list(self.uniform_representatives),
            groups=[list(group) for group in self.uniform_groups])

    def metadata(self):
        result=super().metadata()
        result.update(kind="paper_uniform_fixed_merging",oracle_kind="paper_uniform_fixed",
            baseline_name="Uniform Fixed Merging",tokens_inside_region=693,
            reference_ours_tokens=OURS_TOKENS,token_budget_difference_vs_ours=-4,
            exact_token_budget_match=False,slot_counts_inside_region=[77]*9,
            protected_slots=[],action_slot_compressed=True,blank_slot_compressed=True,
            foreground_slots=[],foreground_topk=0,foreground_score=None,
            sink_topk=0,sink_score=None,dynamic_scoring=False,
            group_partition="same fixed 7x11 evenly-spaced geometric Voronoi partition in all nine slots; squared-distance ties choose row-major representative",
            representative_original_indices=list(self.uniform_representatives),
            slot_groups_identical=True,semantic_protection=False,
            mask_mapping_computation="fixed partition and centroid RoPE prepared outside policy timing; request only binds cached references",
            rope="fixed raw-angle group means at exact geometric centroids, prepared once",
            all_slot_restore="entry residual plus expanded region delta",
            current_restore="entry_residual_plus_expanded_region_delta",
            other_compressed_restore="entry_residual_plus_expanded_region_delta",
            key_masses_static_across_requests=True,zero_mass_keys_possible=False,
            uniform_means_equal_semantic_slot_partition=True)
        return result


def nearest_retained_expansion(representatives,active,patch_indices):
    """196 x retained-count integer distance scratch, never an attention mask."""
    distance=(patch_indices[:,None]//14-representatives[None,:]//14).square()+(
        patch_indices[:,None]%14-representatives[None,:]%14).square()
    distance.masked_fill_(~active[None,:],10000)
    return distance.argmin(1)


class VisualDropPartition:
    """Gather exact visual representatives and nearest-fill dropped patches."""
    identity=False
    def __init__(self,representatives,active,patch_indices,*,selected=0,source_group_masses=None):
        self.representatives=representatives
        self.active=active
        self.selected=selected
        self.masses=active.to(torch.long)  # Attention mass, not represented-group mass.
        self.source_group_masses=source_group_masses
        self.expansion=nearest_retained_expansion(representatives,active,patch_indices)
        self._active_dtypes={}

    @classmethod
    def from_local(cls,partition,patch_indices):
        # All candidates in a cell are fixed row-major original coordinates;
        # only protected holes vary. The first remaining member is retained.
        candidates=partition.cell_indices.masked_fill(~partition.background_mask,196)
        background=candidates.min(1).values.clamp_max(195)
        representatives=torch.cat((partition.singleton_indices,background))
        return cls(representatives,partition.masses>0,patch_indices,
            selected=partition.selected,source_group_masses=partition.masses)

    @classmethod
    def from_groups(cls,groups,device,patch_indices):
        representatives=torch.tensor(tuple(group[0] for group in groups),device=device,dtype=torch.long)
        return cls(representatives,torch.ones(len(groups),device=device,dtype=torch.bool),patch_indices,
            source_group_masses=torch.tensor(tuple(map(len,groups)),device=device,dtype=torch.long))

    def pool(self,source):
        if source.dtype not in self._active_dtypes:
            self._active_dtypes[source.dtype]=self.active.to(source.dtype)
        # No averaging or feature widening; dummy slots are exactly zero.
        return source.index_select(1,self.representatives)*self._active_dtypes[source.dtype][None,:,None]


def restore_drop_slots(packed,entry_full,entry_packed,layout,partitions):
    batch,_,channels=packed.shape;parts=[]
    for slot in range(9):
        begin,end=layout.offsets[slot:slot+2];part=packed[:,begin:end]
        if slot in VISUAL_SLOTS:
            result=part.index_select(1,partitions[slot].expansion).reshape(batch,14,14,channels)
        elif layout.slot_counts[slot]==196:
            result=part.reshape(batch,14,14,channels)
        else:
            delta=part-entry_packed[:,begin:end]
            result=entry_full[:,slot]+delta.index_select(1,partitions[slot].expansion).reshape(batch,14,14,channels)
        parts.append(result.unsqueeze(1))
    return torch.cat(parts,1)


class HardDropOracle(SpatialDynamicOracle):
    """Exact Ours budget, visual gather and nearest fill without visual residual."""
    def __init__(self,net,*,block_start=2,block_end=26,attention_backend="triton",
                 mass_correction=True,denoise_steps=5,triton_config=None,**options):
        expected=dict(spatial_grouping="strict_local",sink_topk=196,sink_group_size=8,
            sink_score="l2",foreground_topk=49,background_group_size=4,
            foreground_slots=(2,3),foreground_score="variance",current_proprio_tokens=9,
            future_proprio_tokens=1,value_tokens=1,fixed_visual_tokens=49,
            preserve_current_residual=False)
        for key,value in options.items():
            if key not in expected or (tuple(value) if key=="foreground_slots" else value)!=expected[key]:
                raise ValueError("Hard Drop requires its preregistered 697-token layout: "+key)
        if mass_correction is not True or attention_backend not in ("dense_sdpa","triton"):
            raise ValueError("Hard Drop requires the shared mass-bias backend for zero-key exclusion")
        super().__init__(net,block_start=block_start,block_end=block_end,
            attention_backend=attention_backend,mass_correction=True,denoise_steps=denoise_steps,
            triton_config=triton_config,**expected)
        if self.layout.slot_counts!=OURS_SLOT_COUNTS:
            raise RuntimeError("Hard Drop must exactly match the Ours 697-position budget")
        self._patch_indices=None

    def prepare(self,*,full_rope=None,fps=None):
        super().prepare(full_rope=full_rope,fps=fps)
        self._patch_indices=torch.arange(196,device=self._full_rope.device,dtype=torch.long)
        for slot in (6,7):
            part=VisualDropPartition.from_groups(fixed_groups(49),self._full_rope.device,self._patch_indices)
            self._static_partitions[slot]=part
            self._static_mass_tensors[slot]=part.masses
        return self

    def _build_request_partition(self,x):
        scores=self._entry_scores(x)
        partitions=dict(self._static_partitions);masses=dict(self._static_mass_tensors)
        partitions[0]=self._identity_partition;masses[0]=self._ones
        for slot in self.foreground_slots:
            source=LocalPartition(scores[slot],self.foreground_topk,self._cell_ids[slot],
                len(self._cell_members[slot]),self._ones,self._selected_ids[slot],
                self._cell_indices[slot],self._cell_valid[slot])
            part=VisualDropPartition.from_local(source,self._patch_indices)
            partitions[slot],masses[slot]=part,part.masses
        self._partitions=tuple(partitions[slot] for slot in range(9));self._scores=scores
        self._set_actual_bias(torch.cat(tuple(masses[slot] for slot in range(9))))
        angles=self._full_rope[:,0,0].reshape(1,9,14,14,-1)
        self.rope=merge_dynamic_slots(angles,self._partitions).reshape(
            self.layout.packed_tokens,1,1,-1).detach().contiguous()
        self._mapping_builds+=1

    def _forward(self,index,block,original,x_B_T_H_W_D,emb_B_T_D,crossattn_emb,
                 rope_emb_L_1_1_D=None,adaln_lora_B_T_3D=None,
                 extra_per_block_pos_emb=None,kv_cache_cfg=None):
        if not self.enabled:
            return original(x_B_T_H_W_D,emb_B_T_D,crossattn_emb,
                rope_emb_L_1_1_D=rope_emb_L_1_1_D,adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                extra_per_block_pos_emb=extra_per_block_pos_emb,kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None:
            raise ValueError("Hard Drop requires no extra position embedding or KV cache")
        if index==0:
            if not self._request_started or self._net_calls>=self.denoise_steps:
                raise RuntimeError("call begin_request before every five-step get_action")
            if x_B_T_H_W_D.shape[1:4]!=(9,14,14) or emb_B_T_D.shape[1] not in (1,9):
                raise ValueError("expected official nine-slot grid and one/nine AdaLN timesteps")
            if self._partitions is None:self._build_request_partition(x_B_T_H_W_D)
            else:self._mapping_reuses+=1
            self._net_calls+=1
            packed=merge_dynamic_slots(x_B_T_H_W_D,self._partitions)
            self._entry=(x_B_T_H_W_D,packed)
        else:packed=x_B_T_H_W_D[:,0,0]
        embedding=emb_B_T_D.expand(-1,9,-1) if emb_B_T_D.shape[1]==1 else emb_B_T_D
        lora=adaln_lora_B_T_3D
        if lora is not None and lora.shape[1]==1:lora=lora.expand(-1,9,-1)
        packed=_packed_block_forward(block,packed,embedding,crossattn_emb,self.rope,lora,self.slot_index)
        if index==len(self.blocks)-1:
            entry_full,entry_packed=self._entry;self._entry=None
            return restore_drop_slots(packed,entry_full,entry_packed,self.layout,self._partitions)
        return packed[:,None,None]

    def baseline_routing_validation(self):
        """Untimed raw ledgers; visual key mass is NOT represented source mass."""
        if self._partitions is None:raise RuntimeError("run a request before inspecting Hard Drop routing")
        slots={}
        for slot in VISUAL_SLOTS:
            part=self._partitions[slot]
            slots[str(slot)]=dict(representative_original_indices=part.representatives.detach().cpu().tolist(),
                active_key_mask=part.active.detach().cpu().tolist(),
                key_masses=part.masses.detach().cpu().tolist(),
                nearest_expansion=part.expansion.detach().cpu().tolist(),
                source_group_masses=part.source_group_masses.detach().cpu().tolist(),
                protected_singletons=part.selected)
        return dict(visual_slots=slots,request=self.request_counters(),
            tokens_inside_region=self.layout.packed_tokens,
            visual_entry="representative gather only",visual_exit="nearest retained representative; no visual entrance residual",
            nearest_tie_rule="first active packed representative in singleton-then-row-major-cell order",
            empty_visual_keys_excluded_every_selected_block=True,
            nonvisual_grouping="blank/action full; current proprio phase9; future proprio/value global mean",
            key_mass_meaning="visual active representative=1 and empty=0; nonvisual actual merged source-token count")

    def spatial_validation(self):
        raise RuntimeError("Hard Drop is not a mass-preserving spatial merge; use baseline_routing_validation")

    def diagnostics(self):
        result=self.baseline_routing_validation()
        result['score_scope']="Step0 shallow variance scores shared over CFG batch; reused next four denoise calls"
        return result

    def metadata(self):
        # Avoid the frozen strict-spatial metadata's mass-preservation claims.
        result=DynamicOracle.metadata(self)
        result.update(kind="paper_hard_drop_nearest_fill",oracle_kind="paper_hard_drop",
            baseline_name="Hard Drop",tokens_inside_region=OURS_TOKENS,
            reference_ours_tokens=OURS_TOKENS,token_budget_difference_vs_ours=0,
            exact_token_budget_match=True,protected_slots=[0,4],action_slot_compressed=False,
            group_partition="current top49 singletons plus one unprotected representative per original2x2 cell; future one representative per original2x2 cell; nearest retained-patch expansion",
            visual_feature_aggregation="gather only; no visual group averaging",
            visual_key_mass="one for an active representative; zero for an empty placeholder",
            nonvisual_key_mass="exact represented source-token count",
            proportional_bias="log key mass only for nonvisual merged slots; visual active bias zero and empty bias -inf",
            rope="exact retained original visual patch angles; nonvisual merged centroids",
            current_high_frequency_residual_retained=False,
            current_restore="nearest representative fill without original entrance residual",
            future_restore="nearest representative fill without original entrance residual",
            other_compressed_restore="nonvisual entry residual plus expanded region delta",
            nearest_tie_rule="first active packed representative in singleton-then-row-major-cell order",
            background_representative="first unprotected row-major member in each original2x2 cell",
            future_representative="top-left member of each original2x2 cell",
            empty_bin_key_mass=0,empty_bin_log_s="negative_infinity",
            empty_bin_queries_computed_but_never_expanded_to_original_tokens=True,
            key_masses_static_across_requests=False,
            slot_group_masses_meaning="actual attention key mass after request; shape-priming placeholder before request",
            placeholder_masses_before_first_request_are_shape_priming_only=True,
            differences_vs_ours=["visual mean replaced with representative gather",
                "visual represented mass removed from attention bias",
                "all visual entrance residuals removed; nearest representative fill at exit"],
            perfect_single_factor_merging_control=False)
        if self._active_key_masses is not None:
            values=self._active_key_masses.detach().cpu().tolist()
            actual=[values[self.layout.offsets[slot]:self.layout.offsets[slot+1]] for slot in range(9)]
            result['actual_key_masses_by_slot']=actual
            result['slot_group_masses']=actual
        return result


def make_paper_oracle(net,config):
    """Runner-compatible plan factory; Ours delegates to its unchanged adapter."""
    options=dict(config);kind=options.pop("oracle_kind",None)
    if kind=="paper_uniform_fixed":return UniformFixedOracle(net,**options)
    if kind=="paper_hard_drop":return HardDropOracle(net,**options)
    return make_spatial_dynamic_oracle(net,config)
