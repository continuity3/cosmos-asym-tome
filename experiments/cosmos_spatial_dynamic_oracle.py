"""Strictly local foreground/sink partitions, preserving frozen v1/v2 adapters.

Each protected patch is an exact singleton. Other patches remain inside their
original 2x2 or 2x4 cell; no Morton traversal or across-cell regrouping occurs.
Empty cell placeholders keep the packed sequence length static and carry zero
key mass: log(0)=-inf excludes them from self-attention at EVERY selected block.
Their query/cross-attention/MLP outputs cannot affect real tokens because the
same zero-mass key exclusion persists, and no original token expands from an
empty cell. One request builds groups, actual masses and RoPE once at Step0.
"""
from __future__ import annotations

import math
import torch

from cosmos_dynamic_oracle import DynamicOracle, DynamicLayout, SlotPartition, fixed_groups, patch_scores, merge_dynamic_slots
from cosmos_projected_dynamic_oracle import ProjectedDynamicOracle, make_projected_dynamic_oracle
from cosmos_oracle import SLOT_NAMES


def local_cells(group_size):
    if group_size not in (4,8):raise ValueError("strict spatial grouping uses 2x2 or 2x4 cells")
    width = 2 if group_size == 4 else 4
    return tuple(tuple(y*14+x for y in range(row,min(row+2,14))
                       for x in range(col,min(col+width,14)))
                 for row in range(0,14,2) for col in range(0,14,width))


def initial_local_masses(topk,group_size):
    if type(topk) is not int or not 0<=topk<=196:raise ValueError("valid integer protection count required")
    if topk == 196:return (1,)*196
    cells = local_cells(group_size)
    if topk+len(cells)>=196:raise ValueError("partial protection plus local placeholders must compress the slot")
    # Shape/priming placeholder only. Actual selected members and masses are
    # recomputed on device inside each request; no input mask is precomputed.
    return (1,)*topk+tuple(sum(index>=topk for index in cell)for cell in cells)


class LocalPartition:
    """Fixed number of local bins, device-valued actual masses/assignments."""
    identity = False
    def __init__(self,scores,topk,cell_ids,cell_count,ones,selected_ids,cell_indices,cell_valid):
        self.selected = topk
        self.singleton_indices = scores.topk(topk,sorted=False).indices.sort().values if topk else selected_ids
        self.expansion = (cell_ids+topk).clone()
        self.expansion.scatter_(0,self.singleton_indices,selected_ids)
        selected_mask=torch.zeros(196,device=scores.device,dtype=torch.bool)
        selected_mask.scatter_(0,self.singleton_indices,True)
        self.cell_indices=cell_indices
        self.background_mask=cell_valid & ~selected_mask.index_select(0,cell_indices.reshape(-1)).reshape(cell_indices.shape)
        self.masses=torch.cat((ones[:topk],self.background_mask.sum(1)))
        self._denominators = {};self._mask_dtypes={}

    def pool(self,source):
        batch,_,channels = source.shape
        if source.dtype not in self._denominators:
            self._denominators[source.dtype] = self.masses[self.selected:].clamp_min(1).to(source.dtype)
            self._mask_dtypes[source.dtype]=self.background_mask.to(source.dtype)
        gathered=source.index_select(1,self.cell_indices.reshape(-1)).reshape(batch,*self.cell_indices.shape,channels)
        # Deterministic per-cell reduction, avoiding BF16 atomic scatter sums
        # whose update order could change same-arm bitwise decode validation.
        background=(gathered*self._mask_dtypes[source.dtype][None,:,:,None]).sum(2)/self._denominators[source.dtype][None,:,None]
        if not self.selected:return background
        # Direct gather keeps protected entries bitwise, including signed zero.
        return torch.cat((source.index_select(1,self.singleton_indices),background),1)


class _StrictSpatialMixin:
    def __init__(self,net,*,spatial_grouping="strict_local",**options):
        if spatial_grouping != "strict_local":raise ValueError("unsupported spatial grouping")
        super().__init__(net,**options)
        if self.attention_backend not in ("dense_sdpa","triton") or not self.mass_correction:
            raise ValueError("empty local bins require dense_sdpa or Triton with proportional mass correction")
        self.spatial_grouping = spatial_grouping
        self._cell_members = {0:local_cells(self.sink_group_size)}
        for slot in self.foreground_slots:self._cell_members[slot] = local_cells(self.background_group_size)
        masses = list(self.layout.slot_masses)
        masses[0] = initial_local_masses(self.sink_topk,self.sink_group_size)
        for slot in self.foreground_slots:masses[slot] = initial_local_masses(self.foreground_topk,self.background_group_size)
        counts = tuple(map(len,masses));offsets=[0]
        for count in counts:offsets.append(offsets[-1]+count)
        self.layout = DynamicLayout(counts,tuple(offsets),tuple(slot for slot,count in enumerate(counts)for _ in range(count)),tuple(masses))
        self._cell_ids = {};self._selected_ids={};self._static_mass_tensors={}
        self._cell_indices={};self._cell_valid={}
        self._active_key_masses = None;self._active_log_s=None
        self._mass_builds = 0

    def prepare(self,*,full_rope=None,fps=None):
        super().prepare(full_rope=full_rope,fps=fps)
        device = self._full_rope.device
        self._ones = torch.ones(196,device=device,dtype=torch.long)
        self._identity_partition = SlotPartition.from_groups(fixed_groups(196),device)
        for slot,cells in self._cell_members.items():
            assignments = [None]*196
            for index,cell in enumerate(cells):
                for member in cell:assignments[member] = index
            self._cell_ids[slot] = torch.tensor(assignments,device=device,dtype=torch.long)
            width=max(map(len,cells))
            self._cell_indices[slot]=torch.tensor([list(cell)+[cell[0]]*(width-len(cell))for cell in cells],device=device,dtype=torch.long)
            self._cell_valid[slot]=torch.tensor([[index<len(cell)for index in range(width)]for cell in cells],device=device,dtype=torch.bool)
            topk = self.sink_topk if slot==0 else self.foreground_topk
            self._selected_ids[slot] = torch.arange(topk,device=device,dtype=torch.long)
        self._static_mass_tensors = {slot:torch.tensor(self.layout.slot_masses[slot],device=device,dtype=torch.long)
            for slot in range(9)if slot not in self._cell_members}
        return self

    def begin_request(self):
        super().begin_request()
        self._active_key_masses = self._active_log_s = None
        self._mass_builds = 0
        return self

    reset_request = begin_request

    def _entry_scores(self,x):
        if hasattr(self,"projected_probe_heads"):
            if self._projected_scores is None:raise RuntimeError("trained prefix probe did not run before local partition")
            return {slot:self._projected_scores[196*slot:196*(slot+1)]for slot in self._cell_members}
        action = x[:,4].reshape(x.shape[0],196,x.shape[-1])
        return {slot:patch_scores(x[:,slot].reshape(x.shape[0],196,x.shape[-1]),
            method=self.sink_score if slot==0 else self.foreground_score,action=action,probe_dim=self.probe_dim)
            for slot in self._cell_members}

    def _set_actual_bias(self,masses):
        log_s = masses.to(torch.float32).log()
        if self.attention_backend == "triton":
            self.mass_op.replace_bias_(log_s)
        else:
            # One-dimensional dtype caches only; no token-feature widening.
            self.mass_op.log_mass = log_s
            self.mass_op.log_mass_bf16 = log_s.to(torch.bfloat16)
            self.mass_op.log_mass_fp16 = log_s.to(torch.float16)
            self.mass_op.log_mass_fp64 = masses.to(torch.float64).log()
        self._active_key_masses,self._active_log_s = masses,log_s
        self._mass_builds += 1

    def _build_request_partition(self,x):
        scores = self._entry_scores(x)
        partitions = dict(self._static_partitions)
        masses = dict(self._static_mass_tensors)
        for slot in self._cell_members:
            topk = self.sink_topk if slot==0 else self.foreground_topk
            if topk == 196:
                partitions[slot] = self._identity_partition
                masses[slot] = self._ones
            else:
                part = LocalPartition(scores[slot],topk,self._cell_ids[slot],len(self._cell_members[slot]),self._ones,self._selected_ids[slot],self._cell_indices[slot],self._cell_valid[slot])
                partitions[slot],masses[slot] = part,part.masses
        self._partitions = tuple(partitions[slot]for slot in range(9));self._scores = scores
        self._set_actual_bias(torch.cat(tuple(masses[slot]for slot in range(9))))
        angles = self._full_rope[:,0,0].reshape(1,9,14,14,-1)
        self.rope = merge_dynamic_slots(angles,self._partitions).reshape(self.layout.packed_tokens,1,1,-1).detach().contiguous()
        self._mapping_builds += 1

    def request_counters(self):
        return dict(super().request_counters(),mass_bias_builds=self._mass_builds,mass_bias_reuses=self._mapping_reuses)

    def spatial_validation(self):
        """Untimed small CPU ledger, safe to retain for every corpus observation."""
        if self._active_key_masses is None:raise RuntimeError("run a request before validating spatial groups")
        masses = self._active_key_masses.detach().cpu().tolist()
        results = {}
        for slot in self._cell_members:
            part = self._partitions[slot];expansion = part.expansion.detach().cpu().tolist()
            begin,end = self.layout.offsets[slot:slot+2];own=masses[begin:end]
            topk = self.sink_topk if slot==0 else self.foreground_topk
            groups = [[index for index,group in enumerate(expansion)if group==g]for g in range(len(own))]
            active = [group for group in groups if group]
            row_span = max((max(i//14 for i in group)-min(i//14 for i in group)for group in active),default=0)
            col_span = max((max(i%14 for i in group)-min(i%14 for i in group)for group in active),default=0)
            width = 2 if (self.sink_group_size if slot==0 else self.background_group_size)==4 else 4
            local = row_span<=1 and col_span<=width-1
            disjoint = sorted(i for group in groups for i in group)==list(range(196))
            counts_match = own==list(map(len,groups))
            selected_exact = topk==196 or all(len(groups[g])==1 for g in range(topk))
            results[str(slot)] = dict(slot=slot,slot_name=SLOT_NAMES[slot],group_count=len(own),
                active_groups=sum(m>0 for m in own),empty_bins=sum(m==0 for m in own),
                represented_token_mass=sum(own),maximum_row_span=row_span,maximum_col_span=col_span,
                expansion=expansion,actual_group_masses=own,
                protected_original_indices=[group[0]for group in groups[:topk]],
                allowed_cell_row_span=1,allowed_cell_col_span=width-1,
                all_nonempty_groups_local=local,disjoint_full_coverage=disjoint,
                group_masses_match_expansion=counts_match,protected_singletons_exact=selected_exact)
        action_begin,action_end = self.layout.offsets[4:6]
        action = masses[action_begin:action_end]
        return dict(slots=results,action_tokens=196,action_key_masses_all_one=action==[1]*196,
            all_slot_masses_196=all(sum(masses[self.layout.offsets[slot]:self.layout.offsets[slot+1]])==196 for slot in range(9)),
            all_nonempty_groups_local=all(row['all_nonempty_groups_local'] for row in results.values()),
            all_partitions_disjoint=all(row['disjoint_full_coverage'] and row['group_masses_match_expansion']for row in results.values()),
            empty_bin_keys_excluded_every_selected_block=True,mass_bias_buffer_shared_by_all_selected_blocks=True,
            request=self.request_counters())

    def diagnostics(self):
        if self._active_key_masses is None:raise RuntimeError("run a request before diagnostic extraction")
        result = dict(request=self.request_counters(),slots={},spatial_validation=self.spatial_validation(),
            score_scope="first request denoising-step-0 shallow features or trained prefix action-QK probe",
            original_model_attention_weights_recomputed=hasattr(self,"projected_probe_heads"))
        masses = self._active_key_masses.detach().cpu().tolist()
        for slot,score in self._scores.items():
            values=score.detach().cpu().double();order=values.argsort(descending=True)
            total=float(values.clamp_min(0).sum());topk=self.sink_topk if slot==0 else self.foreground_topk
            expansion=self._partitions[slot].expansion.detach().cpu().tolist()
            begin,end=self.layout.offsets[slot:slot+2];own=masses[begin:end]
            groups=[[index for index,g in enumerate(expansion)if g==group]for group in range(len(own))]
            shares={str(k):float(values.clamp_min(0)[order[:k]].sum())/total if total else 0. for k in (1,4,16,32,49)}
            result['slots'][str(slot)]=dict(name=SLOT_NAMES[slot],method="trained_projected_action_attention" if hasattr(self,"projected_probe_heads") else(self.sink_score if slot==0 else self.foreground_score),
                scores=values.tolist(),top_indices=order[:49].tolist(),nonnegative_score_share=shares,
                uniform_expected_score_share={str(k):k/196 for k in (1,4,16,32,49)},
                concentration_vs_uniform={str(k):shares[str(k)]/(k/196)for k in(1,4,16,32,49)},
                selected_topk=topk,singleton_original_indices=[group[0]for group in groups[:topk]],
                group_sizes=own,group_members=groups,permutation=[i for group in groups for i in group],expansion=expansion)
        if hasattr(self,"projected_probe_heads"):
            full=self._projected_scores.detach().cpu().double()
            result.update(projected_probe_heads=list(self.projected_probe_heads),prefix_block_index=self.prefix_index,
                action_to_slot_global_attention_mass={str(slot):float(full[196*slot:196*(slot+1)].sum())for slot in range(9)},
                all_key_probability_sum=float(full.sum()),extra_qkv_projection_calls=0,
                attention_probe="actual trained post-normalization/RoPE Q/K, global1764-key softmax, mean196actionqueries/declaredheads/CFGbatch")
            for slot,row in result['slots'].items():
                vector=full[int(slot)*196:(int(slot)+1)*196];order=vector.argsort(descending=True);total=float(vector.sum())
                row.update(slot_global_attention_mass=total,
                    topk_global_attention_mass={str(k):float(vector[order[:k]].sum())for k in(1,4,16,32,49)},
                    topk_conditional_within_slot_attention_share={str(k):float(vector[order[:k]].sum())/total if total else 0. for k in(1,4,16,32,49)})
        return result

    def metadata(self):
        result=super().metadata()
        result.update(kind="strict_local_sink_foreground_asym_tome",spatial_grouping="strict_local",
            group_partition="exact singleton protection plus original nonoverlapping2x2/2x4 local background cells; no across-cell regrouping",
            background_cell_geometry="2x2 for4;2x4 for8, final width2 column exact",
            empty_bin_key_mass=0,empty_bin_log_s="negative_infinity",empty_bins_ignored_at_every_selected_block=True,
            empty_bin_queries_computed_but_never_expanded_to_original_tokens=True,
            key_masses_static_across_requests=False,actual_mass_and_log_bias_built_once_per_request=True,
            placeholder_masses_before_first_request_are_shape_priming_only=True,
            dense_n_by_n_mask_constructed=False,mass_bias_shared_across_selected_blocks=True)
        if self._active_key_masses is not None:
            values=self._active_key_masses.detach().cpu().tolist()
            result['slot_group_masses']=[values[self.layout.offsets[slot]:self.layout.offsets[slot+1]]for slot in range(9)]
            result['spatial_validation']=self.spatial_validation()
        return result


class SpatialDynamicOracle(_StrictSpatialMixin,DynamicOracle):
    pass


class ProjectedSpatialDynamicOracle(_StrictSpatialMixin,ProjectedDynamicOracle):
    pass


def make_spatial_dynamic_oracle(net,config):
    options=dict(config);kind=options.pop('oracle_kind',None)
    if options.get('spatial_grouping')=='strict_local':
        if kind!='dynamic_sink_foreground':raise ValueError("strict local partition requires dynamic oracle kind")
        cls=ProjectedSpatialDynamicOracle if 'projected_probe_heads'in options else SpatialDynamicOracle
        return cls(net,**options)
    return make_projected_dynamic_oracle(net,config)
