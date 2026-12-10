"""CPU-only accuracy-ablation fixtures; no model-quality or CUDA speed claims."""
import argparse
import ast
import importlib
import math
from pathlib import Path
import types
from typing import Optional
import unittest
from unittest.mock import patch

import torch
from torch import nn
from einops import rearrange

import cosmos_accuracy_oracle as oracle
import cosmos_oracle as original
import test_cosmos_oracle as fixture

MODEL_SOURCE = None


def counts(low=1, visual=49, wrist=None):
    result = [low, low, visual, visual, 196, low, visual, visual, low]
    if wrist is not None: result[2] = wrist
    return result


class LayoutTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)

    def test_matrix_counts_and_action_never_compressed(self):
        for low in (1, 4, 16, 196):
            for visual in (49, 98, 196):
                for wrist in (49, 98, 196):
                    sizes = counts(low, visual, wrist)
                    layout = oracle.AccuracyLayout.build(sizes)
                    self.assertEqual(layout.packed_tokens, sum(sizes))
                    self.assertEqual(layout.slot_counts[4], 196)
                    self.assertEqual(layout.slot_masses[4], (1,) * 196)
                    for mass in layout.slot_masses: self.assertEqual(sum(mass), 196)
        self.assertEqual(oracle.AccuracyLayout.build({str(i): v for i, v in enumerate(counts())}).packed_tokens, 396)
        for bad in (counts()[:8], counts(3), counts(1, 25), [1] * 9):
            with self.assertRaises(ValueError): oracle.AccuracyLayout.build(bad)

    def test_uneven_4x4_exact_disjoint_groups_masses_and_centroids(self):
        layout = oracle.AccuracyLayout.build(counts(16))
        self.assertEqual(layout.row_bounds[0], (0, 3, 7, 10, 14))
        self.assertEqual(layout.col_bounds[0], (0, 3, 7, 10, 14))
        self.assertEqual(layout.slot_masses[0], (9, 12, 9, 12, 12, 16, 12, 16,
                                                9, 12, 9, 12, 12, 16, 12, 16))
        observed = [layout.slot_expansion[0].count(i) for i in range(16)]
        self.assertEqual(observed, list(layout.slot_masses[0]))
        t, y, x = torch.meshgrid(torch.arange(9), torch.arange(14), torch.arange(14), indexing="ij")
        angles = torch.stack((t, y, x, t * 100 + y * 10 + x), -1).double().reshape(-1, 1, 1, 4)
        rope = oracle.accuracy_centroid_rope(angles, layout)
        centers = (1., 4.5, 8., 11.5)
        expect = torch.tensor([[0, y, x, y * 10 + x] for y in centers for x in centers], dtype=torch.float64)
        self.assertTrue(torch.equal(rope[:16, 0, 0], expect))
        action_begin, action_end = layout.offsets[4:6]
        self.assertTrue(torch.equal(rope[action_begin:action_end], angles[4 * 196:5 * 196]))

    def test_mean_and_region_residual_bf16_preserve_dtype_and_actions(self):
        x = torch.arange(9 * 14 * 14, dtype=torch.bfloat16).remainder(16).reshape(1, 9, 14, 14, 1)
        for low in (1, 4, 16, 196):
            layout = oracle.AccuracyLayout.build(counts(low))
            merged = oracle.merge_accuracy_slots(x, layout)
            expansion = [torch.tensor(v) for v in layout.slot_expansion]
            for retain in (False, True):
                out = oracle.restore_accuracy_slots(merged, x, merged, layout, expansion, retain)
                self.assertEqual(out.dtype, x.dtype)
                self.assertEqual(out.shape, x.shape)
                for slot in (0, 1, 4, 5, 6, 7, 8):
                    self.assertTrue(torch.equal(out[:, slot], x[:, slot]))
                for slot in (2, 3):
                    self.assertEqual(torch.equal(out[:, slot], x[:, slot]), retain)
            out = oracle.restore_accuracy_slots(merged + 2, x, merged, layout, expansion, True)
            # Uneven-group BF16 means can round across an exponent boundary;
            # computing the region delta in BF16 deliberately retains that
            # native quantization rather than adding FP32 feature casts.
            torch.testing.assert_close(out, x + 2, rtol=0, atol=.125)

    def test_dense_mass_matches_explicit_repeated_identical_keys(self):
        # Proportional mass restores the softmax weight of identical source keys.
        torch.manual_seed(4)
        masses = (1, 2, 3, 7)
        q = torch.randn(2, 4, 2, 3, dtype=torch.float64)
        k, v = torch.randn_like(q), torch.randn_like(q)
        operation = oracle.MassAttentionOp(masses, device="cpu", mass_correction=True)
        actual = operation(q, k, v)
        expanded = torch.repeat_interleave(torch.arange(4), torch.tensor(masses))
        expected = nn.functional.scaled_dot_product_attention(q.transpose(1, 2),
            k.index_select(1, expanded).transpose(1, 2), v.index_select(1, expanded).transpose(1, 2))
        expected = expected.transpose(1, 2).reshape(2, 4, -1)
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-7)
        self.assertEqual(operation.log_mass.shape, (4,))

    def test_dense_no_bias_and_native_dtype_contract(self):
        for dtype in (torch.float64, torch.bfloat16):
            q = torch.randn(1, 4, 2, 4, dtype=dtype)
            op = oracle.MassAttentionOp((1, 1, 1, 1), device="cpu", mass_correction=False)
            actual = op(q, q, q)
            expected = nn.functional.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2))
            self.assertTrue(torch.equal(actual, expected.transpose(1, 2).reshape(1, 4, 8)))
            self.assertEqual(actual.dtype, dtype)

    def test_flex_score_mod_key_mass_contract_without_claiming_cuda_compilation(self):
        module = importlib.import_module("torch.nn.attention.flex_attention")
        def cpu_flex(q, k, v, *, score_mod):
            keys = torch.arange(k.shape[2])
            bias = score_mod(torch.zeros(k.shape[2]), 0, 0, 0, keys)
            return nn.functional.scaled_dot_product_attention(q, k, v,
                attn_mask=bias[None, None, None, :])
        q = torch.randn(1, 4, 2, 4)
        for correction in (False, True):
            with patch("cosmos_accuracy_oracle.torch.compile", side_effect=lambda fn, **kw: fn) as compiler, \
                    patch.object(module, "flex_attention", cpu_flex):
                flex = oracle.MassAttentionOp((1, 2, 3, 7), device="cpu", backend="flex", mass_correction=correction)
                dense = oracle.MassAttentionOp((1, 2, 3, 7), device="cpu", mass_correction=correction)
                torch.testing.assert_close(flex(q, q, q), dense(q, q, q), rtol=0, atol=0)
                self.assertEqual(compiler.call_args.kwargs, dict(fullgraph=True, dynamic=False))

    def test_dense_bias_cache_matches_query_dtype_without_forward_cast(self):
        op = oracle.MassAttentionOp((1, 2, 3, 7), device="cpu", mass_correction=True)
        for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            q = torch.zeros(1, 4, 2, 4, dtype=dtype)
            seen = []
            def checked_sdpa(a, b, c, *, attn_mask, **kwargs):
                self.assertEqual(attn_mask.dtype, a.dtype)
                self.assertEqual(attn_mask.shape, (1, 1, 1, 4))
                seen.append(attn_mask.data_ptr())
                return torch.zeros_like(a)
            with patch("cosmos_accuracy_oracle.nn.functional.scaled_dot_product_attention", checked_sdpa):
                op(q, q, q)
                op(q, q, q)
            self.assertEqual(seen[0], seen[1])
        self.assertEqual(op.log_mass.dtype, torch.float32)

    def test_hot_own_code_no_reflection_sync_or_feature_float_cast(self):
        names = {"_pool_slot", "merge_accuracy_slots", "restore_accuracy_slots", "_forward", "forward"}
        bad = {"bind", "apply_defaults", "equal", "nonzero", "float", "item", "cpu", "numpy", "synchronize"}
        found = []
        for node in ast.walk(ast.parse(Path(oracle.__file__).read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in names:
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in bad:
                        found.append((node.name, call.func.attr))
        self.assertEqual(found, [])


def actual_attention_class(path):
    """Execute the inspected upstream Attention with CPU-only norm/RoPE stubs."""
    class MinimalAttention(nn.Module):
        def forward(self, q, k, v):
            return nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)
    class OtherAttention(nn.Module): pass
    source = ast.parse(Path(path).read_text())
    nodes = [n for n in source.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("Attention", "torch_attention_op")]
    namespace = dict(torch=torch, nn=nn, rearrange=rearrange, Optional=Optional, math=math,
        VideoSize=object, KVCacheConfig=object, MinimalA2AAttnOp=MinimalAttention,
        NattenA2AAttnOp=OtherAttention, NeighborhoodAttention=OtherAttention,
        AttentionOpWithKVCache=OtherAttention, log=types.SimpleNamespace(debug=lambda *a: None),
        te=types.SimpleNamespace(pytorch=types.SimpleNamespace(RMSNorm=lambda size, eps: nn.LayerNorm(size, eps=eps))),
        apply_rotary_pos_emb=lambda x, rope, **kwargs: x)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["Attention"]


class ActualBodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL_SOURCE: raise unittest.SkipTest("Pass --model-source for actual upstream AST")
        cls.Block = fixture.source_block(MODEL_SOURCE)
        cls.Attention = actual_attention_class(MODEL_SOURCE)
        torch.set_num_threads(1)

    setUp = fixture.ActualBlockTests.setUp
    run_net = fixture.ActualBlockTests.run_net

    def plan(self, *, backend="native", mass=False, retain=False):
        return oracle.AccuracyOracle(self.net, [1, 4, 4, 8, 16, 16, 4, 4, 1],
            2, 6, retain, mass, backend, grid=(4, 4)).prepare(full_rope=self.rope)

    def test_packed_body_still_exact_actual_upstream_adaln(self):
        plan = self.plan()
        packed = oracle.merge_accuracy_slots(self.x, plan.layout)
        index = plan.slot_index
        block = self.net.blocks[2]
        expected = block(packed[:, :, None, None], self.emb.index_select(1, index), self.context,
            rope_emb_L_1_1_D=plan.rope, adaln_lora_B_T_3D=self.lora.index_select(1, index))[:, :, 0, 0]
        actual = original._packed_block_forward(block, packed, self.emb, self.context, plan.rope, self.lora, index)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_boundary_once_native_module_hooks_and_output_shape(self):
        plan = self.plan(retain=True)
        seen = []
        handle = self.net.blocks[3].register_forward_pre_hook(lambda m, a: seen.append(tuple(a[0].shape)))
        with patch.object(oracle, "merge_accuracy_slots", wraps=oracle.merge_accuracy_slots) as merge, \
                patch.object(oracle, "restore_accuracy_slots", wraps=oracle.restore_accuracy_slots) as restore:
            with plan: out = self.run_net()
            self.assertEqual(merge.call_count, 1); self.assertEqual(restore.call_count, 1)
        handle.remove()
        self.assertEqual(out.shape, self.x.shape); self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(seen, [(2, 1, 1, plan.layout.packed_tokens, 8)])

    def test_actual_attention_ast_and_operator_module_or_function_restore(self):
        for backend in ("torch", "minimal_a2a"):
            for block in self.net.blocks:
                block.self_attn = self.Attention(8, n_heads=2, head_dim=4, backend=backend).double()
            saved = [block.self_attn.attn_op for block in self.net.blocks]
            forwards = [block.forward for block in self.net.blocks]
            plan = self.plan(backend="dense_sdpa", mass=True, retain=True)
            for _ in range(2):
                with plan:
                    for i, block in enumerate(self.net.blocks):
                        self.assertIs(block.self_attn.attn_op, plan.mass_op if 2 <= i < 6 else saved[i])
                    out = self.run_net()
                    self.assertEqual(out.shape, self.x.shape); self.assertTrue(torch.isfinite(out).all())
                self.assertEqual([b.self_attn.attn_op for b in self.net.blocks], saved)
                self.assertEqual([b.forward for b in self.net.blocks], forwards)

    def test_operator_shape_flattening_exact_actual_attention_contract(self):
        attn = self.Attention(8, n_heads=2, head_dim=4, backend="minimal_a2a").double()
        x = torch.randn(2, 6, 8, dtype=torch.float64)
        expected = attn(x)
        attn.attn_op = oracle.MassAttentionOp((1,) * 6, device="cpu", mass_correction=True)
        self.assertTrue(torch.equal(attn(x), expected))

    def test_metadata_uneven_groups_and_guards(self):
        plan = self.plan()
        meta = plan.metadata()
        self.assertFalse(meta["action_slot_compressed"])
        self.assertEqual(meta["slot_group_masses"][1], [4] * 4)
        self.assertEqual(meta["merge_count_per_net_call"], 1)
        self.assertFalse(meta["quality_preservation_claim"])
        with self.assertRaises(ValueError): self.plan(backend="native", mass=True)
        with plan:
            with self.assertRaises(RuntimeError): plan.prepare(full_rope=self.rope)
        with self.assertRaises(RuntimeError):
            oracle.AccuracyOracle(self.net, plan.layout.slot_counts, 2, 6, grid=(4, 4)).install()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--model-source")
    args, remaining = parser.parse_known_args(); MODEL_SOURCE = args.model_source
    unittest.main(argv=[__file__, *remaining])
