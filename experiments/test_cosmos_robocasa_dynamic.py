import torch
from torch import nn
from cosmos_robocasa_dynamic import RoboCasaDynamicOracle, merge, restore, ACTION, CURRENT

class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.backend='torch'; self.attn_op=nn.Identity()
    def forward(self,x,*args,**kwargs): return x*.01
class Modulation(nn.Module):
    def forward(self,x): return torch.cat((x*.01,x*.01,x*.01),dim=-1)
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.self_attn=Attention(); self.cross_attn=Attention()
        self.use_adaln_lora=False
        self.layer_norm_self_attn=self.layer_norm_cross_attn=self.layer_norm_mlp=nn.Identity()
        self.adaln_modulation_self_attn=Modulation()
        self.adaln_modulation_cross_attn=Modulation(); self.adaln_modulation_mlp=Modulation()
        self.mlp=nn.Identity()
    def forward(self,*args,**kwargs): return args[0]
class Net:
    def __init__(self): self.blocks=[Block() for _ in range(28)]

def test_layout_and_action():
    oracle=RoboCasaDynamicOracle(Net(),attention_backend='dense_sdpa')
    assert oracle.layout.slot_counts == (196,9,98,98,98,196,1,49,49,49,1)
    assert oracle.layout.full_tokens == 2156 and oracle.layout.packed_tokens == 844
    rope=torch.randn(2156,1,1,16)
    oracle.prepare(full_rope=rope).begin_request()
    x=torch.randn(2,11,14,14,8)
    oracle._build_request_partition(x)
    packed=merge(x,oracle._partitions)
    a,b=oracle.layout.offsets[ACTION:ACTION+2]
    assert torch.equal(packed[:,a:b],x[:,ACTION].reshape(2,196,8))
    recovered=restore(packed,x,packed,oracle.layout,oracle._partitions)
    assert torch.equal(recovered,x)
    changed=packed.clone(); changed[:,a:b]+=3
    recovered=restore(changed,x,packed,oracle.layout,oracle._partitions)
    assert torch.equal(recovered[:,ACTION],changed[:,a:b].reshape(2,14,14,8))
    for slot in CURRENT:
        part=oracle._partitions[slot]
        assert part.singleton_indices.numel()==49
        assert part.masses.sum().item()==196
        assert part.masses.shape[0]==98
        assert torch.equal(part.pool(x[:,slot].reshape(2,196,8))[:,:49],
                           x[:,slot].reshape(2,196,8).index_select(1,part.singleton_indices))
    assert torch.isfinite(packed).all() and torch.isfinite(oracle.rope).all()

def test_request_wrapper():
    net=Net(); original=[block.forward for block in net.blocks]
    oracle=RoboCasaDynamicOracle(net,attention_backend='dense_sdpa')
    oracle.prepare(full_rope=torch.randn(2156,1,1,8)).install()
    oracle.begin_request()
    x=torch.randn(1,11,14,14,8)
    for _ in range(4):
        y=x
        for block in net.blocks: y=block(y,torch.ones(1,11,8),None)
        assert tuple(y.shape)==tuple(x.shape) and torch.isfinite(y).all()
    assert (oracle._net_calls,oracle._mapping_builds,oracle._mapping_reuses)==(4,1,3)
    oracle.close()
    assert all(b.forward==old for b,old in zip(net.blocks,original))

if __name__=='__main__':
    test_layout_and_action()
    test_request_wrapper()
    print('PASS: 11-slot 2156 -> 844; blank/action intact; local singleton + 2x2 background; residual restore')
