"""11-slot RoboCasa adaptation of the Cosmos strict-local dynamic oracle.

The source LIBERO adapter is deliberately left untouched.  RoboCasa slot 5 is
the action slot and must never be pooled.  This module requires explicit
single-request resetting before each sampler run, just like its LIBERO sibling.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from cosmos_oracle import FixedVisualOracle, _packed_block_forward
from cosmos_accuracy_oracle import AccuracyOracle, MassAttentionOp
from cosmos_dynamic_oracle import DynamicLayout, SlotPartition, fixed_groups, patch_scores
from cosmos_spatial_dynamic_oracle import LocalPartition, local_cells, initial_local_masses

SLOTS = ('blank', 'current_proprio', 'current_wrist', 'current_primary',
         'current_secondary', 'action', 'future_proprio', 'future_wrist',
         'future_primary', 'future_secondary', 'value')
CURRENT = (2, 3, 4)
FUTURE = (7, 8, 9)
ACTION = 5

@dataclass(frozen=True)
class RoboCasaLayout(DynamicLayout):
    @property
    def full_tokens(self): return 11 * 196

def merge(x, partitions):
    if tuple(x.shape[1:4]) != (11, 14, 14):
        raise ValueError('RoboCasa requires an 11-slot 14x14 grid')
    return torch.cat([p.pool(x[:, i].reshape(x.shape[0], 196, x.shape[-1]))
                      for i, p in enumerate(partitions)], dim=1)

def restore(packed, entry, entry_packed, layout, partitions):
    batch, _, channels = packed.shape
    result = []
    for slot, partition in enumerate(partitions):
        begin, end = layout.offsets[slot:slot+2]
        part = packed[:, begin:end]
        if layout.slot_counts[slot] == 196:
            restored = part.reshape(batch, 14, 14, channels)
        else:
            delta = (part - entry_packed[:, begin:end]).index_select(1, partition.expansion)
            restored = entry[:, slot] + delta.reshape(batch, 14, 14, channels)
        result.append(restored.unsqueeze(1))
    return torch.cat(result, dim=1)

class RoboCasaDynamicOracle(AccuracyOracle):
    def __init__(self, net, *, block_start=2, block_end=26, attention_backend='triton', denoise_steps=5):
        FixedVisualOracle.__init__(self, net, compression=.75, block_start=block_start, block_end=block_end)
        if attention_backend not in ('triton', 'dense_sdpa'):
            raise ValueError('mass-aware attention backend required')
        self.attention_backend, self.mass_correction = attention_backend, True
        self.denoise_steps = denoise_steps
        self._attention_saved = []
        for block in self.blocks:
            attention = block.self_attn
            if not hasattr(attention, 'attn_op'):
                raise ValueError('missing attention backend')
            self._attention_saved.append((attention, attention.attn_op,
                'attn_op' in attention._modules, attention.__dict__.get('attn_op'),
                'attn_op' in attention.__dict__))
        groups = {0:fixed_groups(196), 1:fixed_groups(9, phase=True),
                  5:fixed_groups(196), 6:fixed_groups(1), 10:fixed_groups(1)}
        groups.update({i: fixed_groups(49) for i in FUTURE})
        masses = [None] * 11
        for slot, part in groups.items(): masses[slot] = tuple(map(len, part))
        for slot in CURRENT: masses[slot] = initial_local_masses(49, 4)
        counts = tuple(map(len, masses)); offsets = [0]
        for count in counts: offsets.append(offsets[-1] + count)
        self.layout = RoboCasaLayout(counts, tuple(offsets),
            tuple(i for i, n in enumerate(counts) for _ in range(n)), tuple(masses))
        self._groups = groups
        self.mass_op = None
        self._partitions = None
        self._request_started = False
        self._net_calls = self._mapping_builds = self._mapping_reuses = 0

    def prepare(self, *, full_rope=None, fps=None):
        if self.installed: raise RuntimeError('prepare before install')
        if full_rope is None:
            if fps is None:
                raise ValueError('provide the captured native RoPE or the actual request fps')
            full_rope = self.net.pos_embedder.generate_embeddings((1, 11, 14, 14, int(self.net.model_channels)), fps=fps)
        if full_rope.ndim != 4 or tuple(full_rope.shape[:3]) != (2156, 1, 1):
            raise ValueError('expected official 11-slot RoPE tensor')
        self._full_rope = full_rope.detach().contiguous(); device = full_rope.device
        self.rope = self._full_rope
        self.slot_index = torch.tensor(self.layout.slot_ids, device=device, dtype=torch.long)
        self._static_partitions = {slot:SlotPartition.from_groups(groups, device) for slot,groups in self._groups.items()}
        self._static_masses = {slot:torch.tensor(self.layout.slot_masses[slot],device=device,dtype=torch.long) for slot in self._groups}
        cells = local_cells(4); width = max(map(len, cells)); assignments = [None]*196
        for index, cell in enumerate(cells):
            for member in cell: assignments[member] = index
        self._cell_ids = torch.tensor(assignments, device=device, dtype=torch.long)
        self._cell_indices = torch.tensor([list(cell)+[cell[0]]*(width-len(cell)) for cell in cells],device=device,dtype=torch.long)
        self._cell_valid = torch.tensor([[i<len(cell) for i in range(width)] for cell in cells],device=device,dtype=torch.bool)
        self._ones = torch.ones(196,device=device,dtype=torch.long)
        self._selected = torch.arange(49,device=device,dtype=torch.long)
        if self.attention_backend == 'dense_sdpa':
            self.mass_op = MassAttentionOp(self.layout.key_masses, device=device, backend='dense_sdpa', mass_correction=True)
        else:
            from cosmos_dynamic_attention import TritonMassAttentionOp
            self.mass_op = TritonMassAttentionOp(torch.tensor(self.layout.key_masses,device=device,dtype=torch.float32).log())
        self.prepared = True
        return self

    def begin_request(self):
        if self._entry is not None: raise RuntimeError('inside packed region')
        self._partitions = None; self._request_started = True
        self._net_calls = self._mapping_builds = self._mapping_reuses = 0
        return self

    reset_request = begin_request

    def _build_request_partition(self, x):
        parts = dict(self._static_partitions); masses = dict(self._static_masses)
        for slot in CURRENT:
            source = x[:,slot].reshape(x.shape[0],196,x.shape[-1])
            score = patch_scores(source, method='variance')
            partition = LocalPartition(score,49,self._cell_ids,len(local_cells(4)),
                self._ones,self._selected,self._cell_indices,self._cell_valid)
            parts[slot], masses[slot] = partition, partition.masses
        self._partitions = tuple(parts[i] for i in range(11))
        log_s = torch.cat(tuple(masses[i] for i in range(11))).to(torch.float32).log()
        if self.attention_backend == 'triton': self.mass_op.replace_bias_(log_s)
        else:
            self.mass_op.log_mass = log_s
            self.mass_op.log_mass_bf16 = log_s.to(torch.bfloat16)
            self.mass_op.log_mass_fp16 = log_s.to(torch.float16)
            self.mass_op.log_mass_fp64 = log_s.to(torch.float64)
        angles = self._full_rope[:,0,0].reshape(1,11,14,14,-1)
        self.rope = merge(angles,self._partitions).reshape(self.layout.packed_tokens,1,1,-1).detach().contiguous()
        self._mapping_builds += 1

    def _forward(self, index, block, original, x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                 rope_emb_L_1_1_D=None, adaln_lora_B_T_3D=None, extra_per_block_pos_emb=None, kv_cache_cfg=None):
        if not self.enabled:
            return original(x_B_T_H_W_D,emb_B_T_D,crossattn_emb,rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                            adaln_lora_B_T_3D=adaln_lora_B_T_3D,extra_per_block_pos_emb=extra_per_block_pos_emb,kv_cache_cfg=kv_cache_cfg)
        if extra_per_block_pos_emb is not None or kv_cache_cfg is not None: raise ValueError('unsupported position/cache')
        if index == 0:
            if not self._request_started or self._net_calls >= self.denoise_steps: raise RuntimeError('begin_request required')
            if tuple(x_B_T_H_W_D.shape[1:4]) != (11,14,14) or emb_B_T_D.shape[1] not in (1,11):
                raise ValueError('expected 11-slot RoboCasa shape')
            if self._partitions is None: self._build_request_partition(x_B_T_H_W_D)
            else: self._mapping_reuses += 1
            self._net_calls += 1
            packed = merge(x_B_T_H_W_D,self._partitions); self._entry = (x_B_T_H_W_D,packed)
        else: packed = x_B_T_H_W_D[:,0,0]
        embedding = emb_B_T_D.expand(-1,11,-1) if emb_B_T_D.shape[1] == 1 else emb_B_T_D
        lora = adaln_lora_B_T_3D
        if lora is not None and lora.shape[1] == 1: lora = lora.expand(-1,11,-1)
        packed = _packed_block_forward(block,packed,embedding,crossattn_emb,self.rope,lora,self.slot_index)
        if index == len(self.blocks)-1:
            full, original_packed = self._entry; self._entry = None
            return restore(packed,full,original_packed,self.layout,self._partitions)
        return packed[:,None,None]
