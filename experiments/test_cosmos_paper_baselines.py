"""Paper-baseline engineering tests; random fixtures are never policy evidence.

CPU: CUDA_VISIBLE_DEVICES='' python test_cosmos_paper_baselines.py --model-source PATH
Optional CUDA group: root must schedule an audited GPU window before adding
--cuda. CUDA tests check the real 693/697-position attention contracts only,
not trained policy quality, full-model latency, or task success.
"""
import argparse
import ast
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import cosmos_paper_baselines as paper
import cosmos_dynamic_oracle as dynamic
import cosmos_oracle as base
import test_cosmos_oracle as fixture
from test_cosmos_accuracy_oracle import actual_attention_class
from test_cosmos_spatial_dynamic_oracle import partition


MODEL_SOURCE=None
RUN_CUDA=False


class GeometryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_uniform_partition_is_exact_feature_independent_77_cell_voronoi(self):
        groups,representatives=paper.uniform_voronoi_groups()
        self.assertEqual(len(groups),77);self.assertEqual(len(set(representatives)),77)
        self.assertEqual(sorted(i for group in groups for i in group),list(range(196)))
        for group_index,group in enumerate(groups):
            self.assertIn(representatives[group_index],group)
            for patch_index in group:
                distances=[(patch_index//14-r//14)**2+(patch_index%14-r%14)**2 for r in representatives]
                self.assertEqual(group_index,distances.index(min(distances)))
        self.assertEqual(paper._layout(tuple(groups for _ in range(9))).slot_counts,(77,)*9)
        self.assertEqual(paper._layout(tuple(groups for _ in range(9))).packed_tokens,693)
        for count in (True,49,76,78):
            with self.assertRaises(ValueError):paper.uniform_voronoi_groups(count)

    def test_uniform_mean_preserves_mass_and_matches_true_centroid(self):
        groups,_=paper.uniform_voronoi_groups()
        part=dynamic.SlotPartition.from_groups(groups,'cpu')
        y,x=torch.meshgrid(torch.arange(14),torch.arange(14),indexing='ij')
        points=torch.stack((y,x,y*100+x),-1).double().reshape(1,196,3)
        pooled=part.pool(points)
        self.assertEqual(sum(part.sizes),196)
        for index,group in enumerate(groups):
            torch.testing.assert_close(pooled[:,index],points[:,group].mean(1),rtol=0,atol=0)

    def test_drop_uses_unprotected_exact_members_not_background_means(self):
        local=partition(topk=49,size=4)
        drop=paper.VisualDropPartition.from_local(local,torch.arange(196))
        x=torch.arange(196*3).reshape(1,196,3).to(torch.bfloat16)
        result=drop.pool(x)
        self.assertEqual(result.dtype,x.dtype)
        self.assertEqual(drop.representatives[:49].tolist(),list(range(49)))
        self.assertTrue(torch.equal(drop.masses,drop.active.to(torch.long)))
        self.assertTrue(bool((drop.masses[drop.active]==1).all()))
        self.assertGreater(int((~drop.active).sum()),0)
        for index,(representative,active) in enumerate(zip(drop.representatives.tolist(),drop.active.tolist())):
            if active:
                self.assertTrue(torch.equal(result[:,index],x[:,representative]))
                if index>=49:
                    candidates=local.cell_indices[index-49][local.background_mask[index-49]].tolist()
                    self.assertEqual(representative,min(candidates))
            else:
                self.assertTrue(torch.equal(result[:,index],torch.zeros_like(result[:,index])))
                self.assertNotIn(index,drop.expansion.tolist())

    def test_nearest_fill_uses_all_active_representatives_and_declared_tie(self):
        reps=torch.tensor([1,3,0]);active=torch.tensor([True,True,False])
        expansion=paper.nearest_retained_expansion(reps,active,torch.arange(196))
        # Patch2 is equally far from1 and3; packed index0 wins. Inactive0
        # must not win for original patch0, even though its distance is zero.
        self.assertEqual(expansion[2].item(),0);self.assertEqual(expansion[0].item(),0)
        self.assertNotIn(2,expansion.tolist())
        self.assertEqual(expansion[3].item(),1)

    def test_drop_fixed_future_representatives_are_top_left_of_each_cell(self):
        groups=dynamic.fixed_groups(49)
        drop=paper.VisualDropPartition.from_groups(groups,'cpu',torch.arange(196))
        self.assertEqual(drop.representatives.tolist(),[group[0] for group in groups])
        self.assertEqual(drop.masses.tolist(),[1]*49)
        self.assertTrue(bool(drop.active.all()))

    def test_hot_path_has_no_host_sync_binding_dense_attention_mask_or_widening(self):
        tree=ast.parse(Path(paper.__file__).read_text())
        hot={'_build_request_partition','_forward','pool','nearest_retained_expansion','from_local','restore_drop_slots'}
        forbidden={'item','cpu','tolist','numpy','nonzero','equal','float','synchronize','bind','apply_defaults'}
        for node in ast.walk(tree):
            if isinstance(node,ast.FunctionDef) and node.name in hot:
                calls={c.func.attr for c in ast.walk(node) if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute)}
                self.assertFalse(calls&forbidden,(node.name,calls))
                self.assertNotIn('attn_mask',ast.unparse(node))


class ActualBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL_SOURCE:raise unittest.SkipTest('Pass actual upstream model source')
        cls.Block=fixture.source_block(MODEL_SOURCE)
        cls.Attention=actual_attention_class(MODEL_SOURCE)
        torch.set_num_threads(1)

    def setUp(self):
        fixture.ActualBlockTests.setUp(self)
        self.x=torch.randn(2,9,14,14,8,dtype=torch.float64)
        t,y,x=torch.meshgrid(torch.arange(9),torch.arange(14),torch.arange(14),indexing='ij')
        self.rope=torch.stack((t,y,x,t*100+y*10+x),-1).double().reshape(1764,1,1,4)
        for block in self.net.blocks:
            block.self_attn=self.Attention(8,n_heads=2,head_dim=4,backend='minimal_a2a').double()

    run_net=fixture.ActualBlockTests.run_net

    def plan(self,kind,**options):
        return paper.make_paper_oracle(self.net,dict(oracle_kind=kind,block_start=2,block_end=6,
            attention_backend='dense_sdpa',**options)).prepare(full_rope=self.rope)

    def test_uniform_budget_all_slots_compressed_and_static_centroids(self):
        plan=self.plan('paper_uniform_fixed');before_rope=plan.rope.clone()
        plan.begin_request();plan._build_request_partition(self.x)
        self.assertEqual(plan.layout.slot_counts,(77,)*9)
        self.assertEqual(plan.layout.packed_tokens,693)
        self.assertEqual(tuple(p.sizes for p in plan._partitions),(plan._partitions[0].sizes,)*9)
        for slot,part in enumerate(plan._partitions):
            begin,end=plan.layout.offsets[slot:slot+2]
            expected=part.pool(self.rope[196*slot:196*(slot+1),0,0][None])
            torch.testing.assert_close(plan.rope[begin:end,0,0],expected[0],rtol=0,atol=0)
        plan.begin_request();plan._build_request_partition(self.x*20)
        self.assertTrue(torch.equal(plan.rope,before_rope))
        meta=plan.metadata();self.assertTrue(meta['action_slot_compressed'])
        self.assertFalse(meta['semantic_protection']);self.assertEqual(meta['token_budget_difference_vs_ours'],-4)
        self.assertEqual(meta['sink_topk'],0)

    def test_uniform_zero_region_delta_restores_full_original_all_nine_slots(self):
        plan=self.plan('paper_uniform_fixed');plan.begin_request();plan._build_request_partition(self.x)
        packed=dynamic.merge_dynamic_slots(self.x,plan._partitions)
        restored=dynamic.restore_dynamic_slots(packed,self.x,packed,plan.layout,plan._partitions,True)
        self.assertTrue(torch.equal(restored,self.x))
        # A nonzero action-group delta is shared only by its declared members;
        # compressing action updates is real even though entrance residual stays.
        changed=packed.clone();begin=plan.layout.offsets[4];changed[:,begin]+=1
        restored=dynamic.restore_dynamic_slots(changed,self.x,packed,plan.layout,plan._partitions,True)
        expected=self.x.clone()
        expected[:,4].reshape(2,196,8)[:,list(plan.uniform_groups[0])]+=1
        torch.testing.assert_close(restored,expected,rtol=1e-14,atol=1e-14)

    def test_drop_budget_visual_unit_masses_and_original_coordinate_rope(self):
        plan=self.plan('paper_hard_drop');plan.begin_request()
        scores={slot:-torch.arange(196.) for slot in (0,2,3)}
        with patch.object(plan,'_entry_scores',return_value=scores):plan._build_request_partition(self.x)
        self.assertEqual(plan.layout.slot_counts,paper.OURS_SLOT_COUNTS)
        self.assertEqual(plan.layout.packed_tokens,697)
        masses=plan._active_key_masses
        self.assertTrue(torch.equal(torch.isneginf(plan.mass_op.log_mass),masses==0))
        for slot in paper.VISUAL_SLOTS:
            begin,end=plan.layout.offsets[slot:slot+2];part=plan._partitions[slot]
            self.assertTrue(bool((masses[begin:end][part.active]==1).all()))
            expected=self.rope[196*slot:196*(slot+1),0,0].index_select(0,part.representatives)
            expected=expected*part.active[:,None]
            torch.testing.assert_close(plan.rope[begin:end,0,0],expected,rtol=0,atol=0)
        self.assertEqual(masses[plan.layout.offsets[6]:plan.layout.offsets[7]].tolist(),[1]*49)
        self.assertFalse(plan.metadata()['perfect_single_factor_merging_control'])
        self.assertEqual([value for group in plan.metadata()['slot_group_masses'] for value in group],masses.tolist())

    def test_drop_visual_exit_has_no_hidden_original_residual_and_preserves_blank_action(self):
        plan=self.plan('paper_hard_drop');plan.begin_request();plan._build_request_partition(self.x)
        packed=dynamic.merge_dynamic_slots(self.x,plan._partitions)
        restored=paper.restore_drop_slots(packed,self.x,packed,plan.layout,plan._partitions)
        for slot in paper.VISUAL_SLOTS:
            part=plan._partitions[slot];begin,end=plan.layout.offsets[slot:slot+2]
            expected=packed[:,begin:end].index_select(1,part.expansion).reshape(2,14,14,8)
            self.assertTrue(torch.equal(restored[:,slot],expected))
            self.assertFalse(torch.equal(restored[:,slot],self.x[:,slot]))
        for slot in (0,1,4,5,8):self.assertTrue(torch.equal(restored[:,slot],self.x[:,slot]))
        # Arbitrarily changing the discarded original input cannot leak back
        # through exit restoration once the retained packed states are fixed.
        altered=self.x.clone();altered[:,list(paper.VISUAL_SLOTS)]+=1000
        other=paper.restore_drop_slots(packed,altered,packed,plan.layout,plan._partitions)
        self.assertTrue(torch.equal(restored,other))

    def test_both_real_block_paths_reuse_once_per_request_and_restore_lifecycle(self):
        originals=[block.forward for block in self.net.blocks]
        operations=[block.self_attn.attn_op for block in self.net.blocks]
        for kind in ('paper_uniform_fixed','paper_hard_drop'):
            plan=self.plan(kind);plan.begin_request()
            with plan:
                for _ in range(5):output=self.run_net()
            self.assertEqual(output.shape,self.x.shape);self.assertTrue(bool(torch.isfinite(output).all()))
            counts=plan.request_counters()
            self.assertEqual((counts['net_calls'],counts['mapping_builds'],counts['mapping_reuses']),(5,1,4))
            self.assertEqual([block.forward for block in self.net.blocks],originals)
            self.assertEqual([block.self_attn.attn_op for block in self.net.blocks],operations)
            with plan:
                with self.assertRaises(RuntimeError):self.run_net()
            plan.begin_request()
            with plan:self.run_net()
            self.assertEqual(plan.request_counters()['mapping_builds'],1)

    def test_hard_drop_cannot_change_the_declared_budget_or_restore_policy(self):
        for options in (dict(sink_topk=32),dict(background_group_size=8),
            dict(foreground_score='cosine'),dict(foreground_slots=(2,3,6,7)),
            dict(preserve_current_residual=True),dict(future_proprio_tokens=4)):
            with self.subTest(options=options),self.assertRaises(ValueError):self.plan('paper_hard_drop',**options)
        for kind in ('paper_uniform_fixed','paper_hard_drop'):
            with self.assertRaises(ValueError):self.plan(kind,mass_correction=False)
        ours=dict(oracle_kind='dynamic_sink_foreground',spatial_grouping='strict_local',
            block_start=2,block_end=6,sink_topk=196,background_group_size=4,
            attention_backend='dense_sdpa',mass_correction=True)
        from cosmos_spatial_dynamic_oracle import SpatialDynamicOracle
        self.assertIs(type(paper.make_paper_oracle(self.net,ours)),SpatialDynamicOracle)


class CudaContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RUN_CUDA:raise unittest.SkipTest('GPU tests require root-scheduled --cuda')
        if not torch.cuda.is_available():raise RuntimeError('--cuda requires an available CUDA device')

    def test_real_uniform693_and_drop697_mass_bias_against_fp32_reference_and_empty_isolation(self):
        from cosmos_dynamic_attention import triton_mass_attention
        torch.manual_seed(195)
        groups,_=paper.uniform_voronoi_groups()
        local=partition(topk=49,size=4)
        drop=paper.VisualDropPartition.from_local(local,torch.arange(196))
        uniform=torch.tensor(tuple(len(group) for _ in range(9) for group in groups),device='cuda',dtype=torch.float32)
        drop_masses=torch.cat((torch.ones(196),torch.tensor(tuple(map(len,dynamic.fixed_groups(9,phase=True)))),
            drop.masses,drop.masses,torch.ones(196),torch.tensor([196]),torch.ones(49),torch.ones(49),torch.tensor([196]))).to(device='cuda',dtype=torch.float32)
        for mass in (uniform,drop_masses):
            tokens=mass.numel();self.assertIn(tokens,(693,697))
            q=torch.randn(1,tokens,16,128,device='cuda',dtype=torch.bfloat16)
            k,v=torch.randn_like(q),torch.randn_like(q);bias=mass.log()
            actual=triton_mass_attention(q,k,v,bias)
            qf,kf,vf=(value.transpose(1,2).to(torch.float32) for value in (q,k,v))
            probabilities=(qf@kf.transpose(-1,-2)*(128**-.5)+bias[None,None,None,:]).softmax(-1)
            expected=(probabilities@vf).transpose(1,2).reshape(1,tokens,-1).to(torch.bfloat16)
            torch.testing.assert_close(actual,expected,rtol=.025,atol=.003)
            if tokens==697:
                empty=mass==0;self.assertTrue(bool(empty.any()))
                changed_k,changed_v=k.clone(),v.clone()
                changed_k[:,empty]*=100;changed_v[:,empty]*=100
                changed=triton_mass_attention(q,changed_k,changed_v,bias)
                self.assertTrue(torch.equal(actual.view(torch.uint8),changed.view(torch.uint8)))
                self.assertTrue(bool((probabilities[...,empty]==0).all()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-source');parser.add_argument('--cuda',action='store_true')
    args,remaining=parser.parse_known_args();MODEL_SOURCE=args.model_source;RUN_CUDA=args.cuda
    unittest.main(argv=[__file__,*remaining])
