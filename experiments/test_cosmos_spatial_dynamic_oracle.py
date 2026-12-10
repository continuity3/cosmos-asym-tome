"""Strict local geometry, empty-key isolation and actual Block CPU algebra."""
import argparse
import ast
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import cosmos_spatial_dynamic_oracle as local
import cosmos_dynamic_oracle as dynamic
import cosmos_oracle as base
import test_cosmos_oracle as fixture
from test_cosmos_accuracy_oracle import actual_attention_class

MODEL_SOURCE=None


def partition(topk=49,size=4):
    cells=local.local_cells(size);ids=[None]*196
    for index,cell in enumerate(cells):
        for member in cell:ids[member]=index
    width=max(map(len,cells))
    indices=torch.tensor([list(cell)+[cell[0]]*(width-len(cell))for cell in cells])
    valid=torch.tensor([[index<len(cell)for index in range(width)]for cell in cells])
    return local.LocalPartition(-torch.arange(196.),topk,torch.tensor(ids),len(cells),torch.ones(196,dtype=torch.long),torch.arange(topk),indices,valid)


class GeometryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_cells_partition_grid_with_strict_local_diameter(self):
        for size,count,width in((4,49,2),(8,28,4)):
            cells=local.local_cells(size)
            self.assertEqual(len(cells),count)
            self.assertEqual(sorted(i for cell in cells for i in cell),list(range(196)))
            self.assertEqual(sum(map(len,cells)),196)
            for cell in cells:
                self.assertLessEqual(max(i//14 for i in cell)-min(i//14 for i in cell),1)
                self.assertLessEqual(max(i%14 for i in cell)-min(i%14 for i in cell),width-1)
                diameter=max(math.hypot(a//14-b//14,a%14-b%14)for a in cell for b in cell)
                self.assertLessEqual(diameter,math.sqrt(1+(width-1)**2))
        self.assertEqual([len(c)for c in local.local_cells(8)].count(4),7)

    def test_selected_holes_and_empty_bins_have_exact_zero_mass(self):
        for size in(4,8):
            part=partition(size=size)
            self.assertEqual(part.masses.sum().item(),196)
            self.assertEqual(part.singleton_indices.tolist(),list(range(49)))
            self.assertTrue(bool((part.masses[:49]==1).all()))
            self.assertGreater(int((part.masses==0).sum()),0)
            self.assertEqual(torch.bincount(part.expansion,minlength=len(part.masses)).tolist(),part.masses.tolist())
            for group,mass in enumerate(part.masses.tolist()):
                members=(part.expansion==group).nonzero().flatten().tolist()
                self.assertEqual(len(members),mass)
                if mass and group>=49:
                    self.assertLessEqual(max(i//14 for i in members)-min(i//14 for i in members),1)
                    self.assertLessEqual(max(i%14 for i in members)-min(i%14 for i in members),1 if size==4 else 3)

    def test_bf16_singletons_are_bitwise_exact_including_signed_zero(self):
        part=partition()
        x=torch.randn(2,196,8,dtype=torch.bfloat16)
        x[:,0]=-0.
        pooled=part.pool(x)
        self.assertTrue(torch.equal(pooled[:,:49].contiguous().view(torch.uint8),x[:,:49].contiguous().view(torch.uint8)))
        self.assertEqual(pooled.dtype,x.dtype)
        for group,mass in enumerate(part.masses.tolist()):
            if not mass:self.assertTrue(torch.equal(pooled[:,group],torch.zeros_like(pooled[:,group])))

    def test_actual_mean_centroid_and_unreferenced_empty_cells(self):
        part=partition(size=8)
        x=torch.arange(196*3).reshape(1,196,3).double()
        pooled=part.pool(x)
        for group,mass in enumerate(part.masses.tolist()):
            if mass:
                expected=x[:,part.expansion==group].mean(1)
                torch.testing.assert_close(pooled[:,group],expected,rtol=0,atol=0)
            else:self.assertNotIn(group,part.expansion.tolist())

    def test_no_timed_cpu_scalar_read_dense_mask_or_feature_widening(self):
        tree=ast.parse(Path(local.__file__).read_text())
        hot={'pool','_build_request_partition','_entry_scores','_set_actual_bias','begin_request'}
        forbidden={'item','cpu','tolist','numpy','nonzero','equal','float','synchronize','bind','apply_defaults'}
        for node in ast.walk(tree):
            if isinstance(node,ast.FunctionDef)and node.name in hot:
                calls={c.func.attr for c in ast.walk(node)if isinstance(c,ast.Call)and isinstance(c.func,ast.Attribute)}
                self.assertFalse(calls&forbidden,(node.name,calls))


class ActualBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL_SOURCE:raise unittest.SkipTest('Pass actual model source')
        cls.Block=fixture.source_block(MODEL_SOURCE)
        cls.Attention=actual_attention_class(MODEL_SOURCE)
        torch.set_num_threads(1)

    def setUp(self):
        fixture.ActualBlockTests.setUp(self)
        self.x=torch.randn(2,9,14,14,8,dtype=torch.float64)
        self.rope=torch.randn(1764,1,1,4,dtype=torch.float64)
        for block in self.net.blocks:
            block.self_attn=self.Attention(8,n_heads=2,head_dim=4,backend='minimal_a2a').double()

    run_net=fixture.ActualBlockTests.run_net

    def plan(self,projected=False,**options):
        config=dict(oracle_kind='dynamic_sink_foreground',spatial_grouping='strict_local',
            block_start=2,block_end=6,sink_topk=32,sink_group_size=8,
            background_group_size=4,attention_backend='dense_sdpa',mass_correction=True)
        if projected:config['projected_probe_heads']=[0,1]
        config.update(options)
        return local.make_spatial_dynamic_oracle(self.net,config).prepare(full_rope=self.rope)

    def test_static_shape_dynamic_mass_bias_is_built_once_and_reused_four_steps(self):
        plan=self.plan();plan.begin_request()
        self.assertEqual(plan.layout.slot_counts,(60,9,98,98,196,1,49,49,1))
        self.assertEqual(plan.layout.packed_tokens,561)
        with plan:
            for _ in range(5):output=self.run_net()
        self.assertTrue(bool(torch.isfinite(output).all()));self.assertEqual(output.shape,self.x.shape)
        counters=plan.request_counters()
        self.assertEqual((counters['mapping_builds'],counters['mapping_reuses']),(1,4))
        self.assertEqual((counters['mass_bias_builds'],counters['mass_bias_reuses']),(1,4))
        self.assertTrue(torch.equal(torch.isneginf(plan.mass_op.log_mass),plan._active_key_masses==0))
        self.assertEqual(plan.mass_op.log_mass.shape,(561,))
        validation=plan.spatial_validation()
        self.assertTrue(validation['all_nonempty_groups_local'])
        self.assertTrue(validation['all_slot_masses_196']);self.assertTrue(validation['all_partitions_disjoint'])
        self.assertEqual(len(validation['slots']['2']['expansion']),196)
        self.assertEqual(len(validation['slots']['2']['protected_original_indices']),49)

    def test_actual_key_mask_excludes_empty_states_after_every_region_block(self):
        plan=self.plan();plan.begin_request()
        with patch.object(plan,'_entry_scores',return_value={slot:-torch.arange(196.)for slot in (0,2,3)}):
            plan._build_request_partition(self.x)
        packed=dynamic.merge_dynamic_slots(self.x,plan._partitions)
        index=plan.slot_index;empty=plan._active_key_masses==0
        # Force empty bins for the engineering input, independent of random masks.
        self.assertGreater(int(empty.sum()),0)
        original=packed.clone();perturbed=packed.clone();perturbed[:,empty]=torch.randn_like(perturbed[:,empty])*100
        saved=[block.self_attn.attn_op for block in plan.blocks]
        for block in plan.blocks:block.self_attn.attn_op=plan.mass_op
        try:
            for block in plan.blocks:
                original=base._packed_block_forward(block,original,self.emb,self.context,plan.rope,self.lora,index)
                perturbed=base._packed_block_forward(block,perturbed,self.emb,self.context,plan.rope,self.lora,index)
                torch.testing.assert_close(perturbed[:,~empty],original[:,~empty],rtol=1e-12,atol=1e-12)
                # Later cross-attention/MLP may change placeholders, but they
                # remain zero-mass keys for the following self-attention.
                self.assertTrue(torch.equal(torch.isneginf(plan.mass_op.log_mass),empty))
        finally:
            for block,operation in zip(plan.blocks,saved):block.self_attn.attn_op=operation

    def test_zero_delta_and_empty_queries_never_expand_into_full_output(self):
        plan=self.plan();plan.begin_request();plan._build_request_partition(self.x)
        packed=dynamic.merge_dynamic_slots(self.x,plan._partitions)
        changed=packed.clone();changed[:,plan._active_key_masses==0]=987.
        result=dynamic.restore_dynamic_slots(changed,self.x,packed,plan.layout,plan._partitions,True)
        self.assertTrue(torch.equal(result,self.x))
        begin,end=plan.layout.offsets[4:6]
        self.assertTrue(torch.equal(packed[:,begin:end],self.x[:,4].reshape(2,196,8)))

    def test_centroids_use_actual_local_members_and_empty_denominator_is_finite(self):
        t,y,x=torch.meshgrid(torch.arange(9),torch.arange(14),torch.arange(14),indexing='ij')
        self.rope=torch.stack((t,y,x,t*100+y*10+x),-1).double().reshape(1764,1,1,4)
        plan=self.plan();plan.begin_request();plan._build_request_partition(self.x)
        self.assertTrue(bool(torch.isfinite(plan.rope).all()))
        for slot in (0,2,3):
            expansion=plan._partitions[slot].expansion
            start,end=plan.layout.offsets[slot:slot+2]
            masses=plan._active_key_masses[start:end]
            for group,mass in enumerate(masses.tolist()):
                if mass:
                    expected=self.rope[196*slot:196*(slot+1)][expansion==group].mean(0)
                    torch.testing.assert_close(plan.rope[start+group],expected,rtol=0,atol=1e-13)
                else:self.assertTrue(torch.equal(plan.rope[start+group],torch.zeros_like(plan.rope[start+group])))

    def test_projected_real_qk_and_strict_geometry_both_reuse_one_partition(self):
        plan=self.plan(projected=True);plan.begin_request()
        with plan:
            for _ in range(5):self.run_net()
        info=plan.diagnostics();counter=plan.request_counters()
        self.assertEqual((counter['projected_probe_builds'],counter['projected_probe_reuses']),(1,4))
        self.assertTrue(info['spatial_validation']['all_nonempty_groups_local'])
        self.assertEqual(info['slots']['0']['method'],'trained_projected_action_attention')
        self.assertAlmostEqual(info['all_key_probability_sum'],1.,places=12)

    def test_full_identity_policy_and_module_lifecycle(self):
        expected=self.run_net()
        saved=[block.self_attn.attn_op for block in self.net.blocks]
        plan=self.plan(sink_topk=196,foreground_topk=196,current_proprio_tokens=196,
            future_proprio_tokens=196,value_tokens=196,fixed_visual_tokens=196)
        plan.begin_request()
        with plan:actual=self.run_net()
        torch.testing.assert_close(actual,expected,rtol=1e-11,atol=1e-11)
        self.assertEqual([block.self_attn.attn_op for block in self.net.blocks],saved)
        self.assertTrue(bool((plan._active_key_masses==1).all()))

    def test_unbiased_empty_bins_are_forbidden_and_unflagged_old_factory_unchanged(self):
        with self.assertRaises(ValueError):self.plan(attention_backend='native',mass_correction=False)
        with self.assertRaises(ValueError):self.plan(mass_correction=False)
        with self.assertRaises(ValueError):self.plan(background_group_size=3)
        with self.assertRaises(ValueError):self.plan(foreground_topk=147)
        config=dict(oracle_kind='dynamic_sink_foreground',block_start=2,block_end=6)
        self.assertIs(type(local.make_spatial_dynamic_oracle(self.net,config)),dynamic.DynamicOracle)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model-source')
    args,remaining=parser.parse_known_args();MODEL_SOURCE=args.model_source
    unittest.main(argv=[__file__,*remaining])
