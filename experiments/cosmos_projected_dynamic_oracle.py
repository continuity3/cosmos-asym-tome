"""Action-guided partitions from the prefix attention's existing trained Q/K.

The prefix TE operation executes unchanged. Its already projected, RMS-normalized
and RoPE-transformed Q/K feed a one-time action-query-to-all-keys probe. CUDA
uses BF16/FP16 inputs with FP32 Triton dot accumulation and FP32 global softmax;
no FP32 hidden/Q/K tensor or all-query N-by-N attention matrix is materialized.
The probe, group selection and centroid construction all remain inside the
first measured get_action call. Four later steps reuse the same partition.

This is an importance estimate from predeclared trained heads, not a claim that
those heads represent all learned attention behavior. Head choices are explicit
configuration, never selected retrospectively from candidate error.
"""
from __future__ import annotations

import torch
from torch import nn

from cosmos_dynamic_oracle import DynamicOracle, merge_dynamic_slots, select_partition

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None


if triton is not None:
    @triton.jit
    def _action_logits(Q, K, Heads, Out,
            q_b, q_s, q_h, k_b, k_s, k_h,
            H_SELECTED: tl.constexpr, D: tl.constexpr,
            M: tl.constexpr, N: tl.constexpr, QUERY_OFFSET: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        bh = tl.program_id(2)
        batch, selected_head = bh // H_SELECTED, bh % H_SELECTED
        head = tl.load(Heads + selected_head)
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        dims = tl.arange(0, D)
        q = tl.load(Q + batch*q_b + (rows[:, None]+QUERY_OFFSET)*q_s + head*q_h + dims[None, :],
            mask=rows[:, None] < M, other=0)
        k = tl.load(K + batch*k_b + cols[None, :]*k_s + head*k_h + dims[:, None],
            mask=cols[None, :] < N, other=0)
        scores = tl.dot(q, k) * (D ** -.5)
        tl.store(Out + bh*M*N + rows[:, None]*N + cols[None, :], scores,
            mask=(rows[:, None] < M) & (cols[None, :] < N))


def action_attention_probabilities(q, k, heads, *, action_offset=784, action_tokens=196):
    """Exact global-key normalization of predeclared head probe scores.

    CPU supports FP64 engineering references. CUDA exclusively uses the scoped
    Triton QK tile kernel, preserving BF16/FP16 Q/K and FP32 score accumulation.
    The caller must prime this specialization before measuring policy latency.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape[1] != 1764:
        raise ValueError("expected matching full nine-slot prefix Q/K [B,1764,H,D]")
    if heads.ndim != 1 or heads.dtype != torch.long or heads.device != q.device:
        raise ValueError("prepared same-device int64 trained-head identities required")
    if action_offset != 784 or action_tokens != 196:
        raise ValueError("the action query is exactly slot4's196 full tokens")
    if q.device != k.device or q.dtype != k.dtype or q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("matching device/dtype and contiguous head dimensions required")
    if q.is_cuda:
        if triton is None or q.dtype not in (torch.bfloat16, torch.float16) or q.shape[-1] not in (32,64,128):
            raise ValueError("CUDA projected probe requires Triton and BF16/FP16 head dimension32/64/128")
        count = heads.shape[0]
        logits = torch.empty((q.shape[0], count, action_tokens, 1764), device=q.device, dtype=torch.float32)
        _action_logits[(triton.cdiv(action_tokens,32),triton.cdiv(1764,64),q.shape[0]*count)](
            q,k,heads,logits,*q.stride()[:3],*k.stride()[:3],count,q.shape[-1],
            action_tokens,1764,action_offset,32,64,num_warps=4,num_stages=2)
    else:
        # CPU-only oracle/reference path; production CUDA never widens Q/K.
        query = q[:,action_offset:action_offset+action_tokens].index_select(2,heads).permute(0,2,1,3)
        key = k.index_select(2,heads).permute(0,2,3,1)
        logits = torch.matmul(query,key) * (q.shape[-1] ** -.5)
    return logits.softmax(-1)


class _ProjectedProbeAttention(nn.Module):
    """Call the exact saved operation, then observe its already available Q/K."""
    def __init__(self, original, owner):
        super().__init__()
        self.original, self.owner = original, owner

    def forward(self, q, k, v, *args, **kwargs):
        output = self.original(q,k,v,*args,**kwargs)
        self.owner._observe_projected_qk(q,k)
        return output

    def set_context_parallel_group(self,*args,**kwargs):
        method = getattr(self.original,"set_context_parallel_group",None)
        if method is not None: return method(*args,**kwargs)
        if (args and args[0] is not None) or kwargs.get("process_group") is not None:
            raise ValueError("projected probe supports single-rank inference only")


class ProjectedDynamicOracle(DynamicOracle):
    def __init__(self, net, *, projected_probe_heads=(0,8), **options):
        options.setdefault("sink_score","action_attention")
        options.setdefault("foreground_score","action_attention")
        super().__init__(net,**options)
        if self.block_start < 1:
            raise ValueError("projected probe requires an untouched prefix block")
        self.prefix_index = self.block_start - 1
        self.prefix_attention = net.blocks[self.prefix_index].self_attn
        if not hasattr(self.prefix_attention,"attn_op"):
            raise ValueError("prefix attention must expose its native attn_op")
        heads = tuple(projected_probe_heads)
        count = self.prefix_attention.n_heads
        if not heads or len(heads) != len(set(heads)) or any(type(h) is not int or not 0<=h<count for h in heads):
            raise ValueError("predeclare distinct valid trained attention heads")
        self.projected_probe_heads = heads
        self._prefix_original = self.prefix_attention.attn_op
        self._prefix_saved = ("attn_op" in self.prefix_attention._modules,
            self.prefix_attention.__dict__.get("attn_op"),"attn_op" in self.prefix_attention.__dict__)
        self._prefix_wrapper = _ProjectedProbeAttention(self._prefix_original,self)
        self._prefix_installed = False
        self._head_indices = None
        self._projected_scores = None
        self._probe_builds = self._probe_reuses = 0
        self._probe_primed = False

    def prepare(self, *, full_rope=None, fps=None):
        super().prepare(full_rope=full_rope,fps=fps)
        self._head_indices = torch.tensor(self.projected_probe_heads,device=self._full_rope.device,dtype=torch.long)
        return self

    def prime_attention(self, *, batch_size=1, dtype=torch.bfloat16):
        super().prime_attention(batch_size=batch_size,dtype=dtype)
        attention = self.prefix_attention
        q = torch.zeros((batch_size,1764,attention.n_heads,attention.head_dim),
            device=self._full_rope.device,dtype=dtype)
        with torch.inference_mode():
            action_attention_probabilities(q,q,self._head_indices).mean((0,1,2))
            if q.is_cuda:torch.cuda.synchronize(q.device)
        self._probe_primed = True
        return self

    def begin_request(self):
        super().begin_request()
        self._projected_scores = None
        self._probe_builds = self._probe_reuses = 0
        return self

    reset_request = begin_request

    def _observe_projected_qk(self,q,k):
        if not self.enabled:return
        if not self._request_started:
            raise RuntimeError("begin_request() must precede the first prefix attention")
        if self._projected_scores is not None:
            self._probe_reuses += 1
            return
        if q.is_cuda and not self._probe_primed:
            raise RuntimeError("prime_attention() must compile the projected probe outside policy timing")
        probabilities = action_attention_probabilities(q,k,self._head_indices)
        self._projected_scores = probabilities.mean((0,1,2)).detach()
        self._probe_builds += 1

    def _build_request_partition(self,x):
        if self._projected_scores is None:
            raise RuntimeError("prefix native attention did not provide the step0 trained Q/K probe")
        scores = self._projected_scores
        partitions = dict(self._static_partitions)
        sink = scores[:196]
        partitions[0] = select_partition(sink,self.sink_topk,self.sink_group_size,
            self._morton_rank,self._dynamic_group_ids[0])
        self._scores = {0:sink}
        for slot in self.foreground_slots:
            score = scores[slot*196:(slot+1)*196]
            partitions[slot] = select_partition(score,self.foreground_topk,self.background_group_size,
                self._morton_rank,self._dynamic_group_ids[slot])
            self._scores[slot] = score
        self._partitions = tuple(partitions[slot] for slot in range(9))
        angles = self._full_rope[:,0,0].reshape(1,9,14,14,-1)
        self.rope = merge_dynamic_slots(angles,self._partitions).reshape(self.layout.packed_tokens,1,1,-1).detach().contiguous()
        self._mapping_builds += 1

    def install(self):
        if self.installed:return self
        if self.prefix_attention.attn_op is not self._prefix_original:
            raise RuntimeError("another adapter owns the prefix attention operation")
        super().install()
        try:
            self.prefix_attention.attn_op = self._prefix_wrapper
            self._prefix_installed = True
        except BaseException:
            self.close();raise
        return self

    def close(self):
        if self._prefix_installed:
            if self.prefix_attention.attn_op is not self._prefix_wrapper:
                raise RuntimeError("another adapter replaced the prefix Q/K observer")
            attention = self.prefix_attention
            attention._modules.pop("attn_op",None);attention.__dict__.pop("attn_op",None)
            had_module,local,had_local = self._prefix_saved
            if had_module:attention._modules["attn_op"] = self._prefix_original
            elif had_local:attention.__dict__["attn_op"] = local
            self._prefix_installed = False
        super().close()

    def request_counters(self):
        return dict(super().request_counters(),projected_probe_builds=self._probe_builds,
                    projected_probe_reuses=self._probe_reuses)

    def diagnostics(self):
        result = super().diagnostics()
        full = self._projected_scores.detach().cpu().double()
        result.update(attention_probe="actual predeclared trained-head Q/K after native RMSNorm and RoPE; action196queries globally normalized over all1764keys",
            projected_probe_heads=list(self.projected_probe_heads),prefix_block_index=self.prefix_index,
            original_model_attention_weights_recomputed=True,
            extra_qkv_projection_calls=0,score_scope="step0 prefix self-attention; mean across selected heads, all196actionqueries and CFG batch",
            action_to_slot_global_attention_mass={str(slot):float(full[196*slot:196*(slot+1)].sum()) for slot in range(9)},
            all_key_probability_sum=float(full.sum()),original_te_attention_operation_preserved=True)
        for slot,row in result["slots"].items():
            values = full[196*int(slot):196*(int(slot)+1)]
            total = float(values.sum());order = values.argsort(descending=True)
            row.update(method="trained_projected_action_attention",score_domain="global key softmax probability",
                slot_global_attention_mass=total,
                topk_global_attention_mass={str(k):float(values[order[:k]].sum()) for k in (1,4,16,32,49)},
                topk_conditional_within_slot_attention_share={str(k):float(values[order[:k]].sum())/total if total else 0. for k in (1,4,16,32,49)})
        return result

    def metadata(self):
        result = super().metadata()
        result.update(kind="trained_projected_qk_action_guided_asym_tome",projected_probe_heads=list(self.projected_probe_heads),
            prefix_probe_block_index=self.prefix_index,foreground_score="trained_projected_action_attention",
            sink_score="trained_projected_action_attention",light_action_probe=False,
            probe_input="existing trained Q/K after original projection,RMSNorm,RoPE; no extra projections",
            probe_query_count=196,probe_key_count=1764,probe_softmax_domain="all1764keys",
            probe_aggregation="mean of all196actionqueries, predeclared selectedheads and CFGbatch",
            probe_mapping_computation="once per request at step0 prefix attention; all scoring included in policy wall and fullDiT CUDA timing",
            probe_selected_region_cuda_excludes_prefix_score=True,
            probe_cuda_implementation="Triton BF16/FP16 QK dot to FP32 logits then FP32 softmax; no hidden/Q/K FP32 materialization",
            probe_dense_score_shape=["CFGbatch",len(self.projected_probe_heads),196,1764],
            full_n_by_n_attention_matrix_materialized=False,
            original_model_qk_recomputation=True,extra_qkv_projection_calls=0,
            original_prefix_te_attention_operation_preserved=True,probe_compilation_primed_before_timing=self._probe_primed,
            trained_attention_head_selection_predeclared=True)
        return result


def make_projected_dynamic_oracle(net,config):
    options = dict(config)
    kind = options.pop("oracle_kind",None)
    if "projected_probe_heads" in options:
        if kind != "dynamic_sink_foreground":raise ValueError("trained projected probe requires dynamic oracle kind")
        return ProjectedDynamicOracle(net,**options)
    from cosmos_dynamic_oracle import make_dynamic_oracle
    return make_dynamic_oracle(net,config)
