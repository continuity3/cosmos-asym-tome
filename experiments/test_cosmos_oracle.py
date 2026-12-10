"""CPU engineering fixtures, including the exact inspected upstream Block body.

Run CUDA_VISIBLE_DEVICES='' python test_cosmos_oracle.py --model-source PATH.
Tiny random weights and CPU SDPA are used only to test algebra/layout/lifecycle;
they are not model-quality, fused-CUDA-backend or performance measurements.
"""
import argparse
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import types
from typing import Optional
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from einops import rearrange

import cosmos_oracle as oracle

MODEL_SOURCE = None


def source_block(path):
    """Execute the exact Block/GPT2FeedForward definitions without CUDA TE imports.

Attention is an explicitly CPU-only SDPA fixture.  All three AdaLN projections,
norms, residuals, reshape and cross-attention calls remain the upstream body.
    """
    class FixtureAttention(nn.Module):
        def __init__(self, query_dim, context_dim=None, n_heads=2, head_dim=4, **kwargs):
            super().__init__()
            self.backend = kwargs.get("backend", "torch")
            self.n_heads = n_heads
            self.head_dim = head_dim
            self.q = nn.Linear(query_dim, n_heads * head_dim, bias=False)
            self.k = nn.Linear(context_dim or query_dim, n_heads * head_dim, bias=False)
            self.v = nn.Linear(context_dim or query_dim, n_heads * head_dim, bias=False)
            self.out = nn.Linear(n_heads * head_dim, query_dim, bias=False)
            self.lengths = []

        def forward(self, x, context=None, rope_emb=None, video_size=None, kv_cache_cfg=None):
            self.lengths.append(x.shape[1])
            source = x if context is None else context
            q = self.q(x).reshape(x.shape[0], x.shape[1], self.n_heads, self.head_dim)
            k = self.k(source).reshape(source.shape[0], source.shape[1], self.n_heads, self.head_dim)
            v = self.v(source).reshape(source.shape[0], source.shape[1], self.n_heads, self.head_dim)
            # A deterministic positional perturbation makes a wrong RoPE cache
            # observable in body-parity tests without requiring CUDA TE RoPE.
            if context is None and rope_emb is not None:
                angle = rope_emb[:, 0, 0, :self.head_dim].to(q).unsqueeze(0).unsqueeze(2)
                q = q + angle * 0.001
                k = k + angle * 0.001
            result = nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.out(result.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))

        def init_weights(self):
            pass

    @dataclass
    class VideoSize:
        T: int
        H: int
        W: int

    class NoAutocast:
        @staticmethod
        def autocast(device_type, enabled=False, dtype=None):
            if enabled:
                raise AssertionError("FP32 strategy must remain disabled")
            return torch.autocast("cpu", enabled=False)

    tree = ast.parse(Path(path).read_text())
    wanted = {"Block", "GPT2FeedForward"}
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in wanted]
    if {node.name for node in nodes} != wanted:
        raise RuntimeError("actual upstream definitions are missing")
    namespace = dict(torch=torch, nn=nn, math=math, Optional=Optional, amp=NoAutocast,
                     rearrange=rearrange, VideoSize=VideoSize, KVCacheConfig=object,
                     Attention=FixtureAttention, I2VCrossAttention=FixtureAttention)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["Block"]


class LayoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_counts_and_protected_slot_order(self):
        for compression, visual, total in ((0, 196, 1764), (0.5, 98, 1372), (0.75, 49, 1176)):
            layout = oracle.FixedLayout.build(compression=compression)
            self.assertEqual(layout.packed_tokens, total)
            self.assertEqual(len(layout.slot_ids), total)
            for slot, count in enumerate(layout.slot_counts):
                self.assertEqual(count, visual if slot in oracle.VISUAL_SLOTS else 196)
                self.assertEqual(layout.slot_ids[layout.offsets[slot]:layout.offsets[slot + 1]], (slot,) * count)

    def test_invalid_layouts_fail_closed(self):
        for grid, ratio in (((14, 13), .5), ((13, 14), .75), ((0, 14), .5), ((14, 14), .6)):
            with self.assertRaises(ValueError):
                oracle.FixedLayout.build(grid, ratio)

    def test_horizontal_pair_and_square_group_members(self):
        x = torch.arange(9 * 4 * 4, dtype=torch.float64).reshape(1, 9, 4, 4, 1)
        for compression in (.5, .75):
            layout = oracle.FixedLayout.build((4, 4), compression)
            packed = oracle.merge_slots(x, layout)
            for slot in range(9):
                actual = packed[:, layout.offsets[slot]:layout.offsets[slot + 1]]
                if slot not in oracle.VISUAL_SLOTS:
                    self.assertTrue(torch.equal(actual, x[:, slot].reshape(1, 16, 1)))
                    continue
                expected = []
                step_h = 1 if compression == .5 else 2
                for row in range(0, 4, step_h):
                    for col in range(0, 4, 2):
                        expected.append(x[:, slot, row:row + step_h, col:col + 2].mean((1, 2)))
                self.assertTrue(torch.equal(actual, torch.stack(expected, dim=1)))

    def test_future_retains_high_frequency_current_discards_and_control_exact(self):
        # Keep the +2 region delta exactly representable in BF16; large means
        # crossing an exponent boundary legitimately round the region delta.
        x = torch.arange(9 * 4 * 4, dtype=torch.bfloat16).remainder(16).reshape(1, 9, 4, 4, 1)
        for compression in (.5, .75):
            layout = oracle.FixedLayout.build((4, 4), compression)
            entry = oracle.merge_slots(x, layout)
            out = oracle.restore_slots(entry, x, entry, layout)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, torch.bfloat16)
            for slot in oracle.PROTECTED_SLOTS + oracle.FUTURE_VISUAL_SLOTS:
                self.assertTrue(torch.equal(out[:, slot], x[:, slot]))
            for slot in oracle.CURRENT_VISUAL_SLOTS:
                self.assertFalse(torch.equal(out[:, slot], x[:, slot]))
            changed = entry + 2
            out = oracle.restore_slots(changed, x, entry, layout)
            for slot in oracle.FUTURE_VISUAL_SLOTS + oracle.PROTECTED_SLOTS:
                self.assertTrue(torch.equal(out[:, slot], x[:, slot] + 2))

    def test_centroid_rope_uses_raw_affine_angles_and_preserves_protected(self):
        t, h, w = torch.meshgrid(torch.arange(9), torch.arange(4), torch.arange(4), indexing="ij")
        full = torch.stack((t * 100 + h * 10 + w, t, h, w), -1).to(torch.float64).reshape(-1, 1, 1, 4)
        for compression in (.5, .75):
            layout = oracle.FixedLayout.build((4, 4), compression)
            cached = oracle.centroid_rope(full, layout)
            self.assertEqual(cached.shape, (layout.packed_tokens, 1, 1, 4))
            start = layout.offsets[2]
            expected = torch.tensor([200.5, 2, 0, .5], dtype=torch.float64) if compression == .5 else torch.tensor([205.5, 2, .5, .5], dtype=torch.float64)
            self.assertTrue(torch.equal(cached[start, 0, 0], expected))
            for slot in oracle.PROTECTED_SLOTS:
                self.assertTrue(torch.equal(cached[layout.offsets[slot]:layout.offsets[slot + 1]], full[slot * 16:(slot + 1) * 16]))
        with self.assertRaises(ValueError):
            oracle.centroid_rope(full[:, 0], layout)

    def test_hot_adapter_has_no_forbidden_reflection_sync_or_feature_float_cast(self):
        tree = ast.parse(Path(oracle.__file__).read_text())
        names = {"merge_slots", "restore_slots", "_mean_visual", "_expand_visual", "_packed_block_forward", "_modulation", "_forward", "block_forward", "cached_forward"}
        forbidden = {"bind", "apply_defaults", "equal", "nonzero", "float", "item", "cpu", "numpy", "synchronize"}
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr in forbidden:
                        found.add((node.name, call.func.attr))
        self.assertEqual(found, set())


class ActualBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL_SOURCE:
            raise unittest.SkipTest("Pass --model-source to test the actual upstream Block body")
        cls.Block = source_block(MODEL_SOURCE)
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(34)
        Block = self.Block
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([Block(8, 8, 2, mlp_ratio=2, backend="torch", use_adaln_lora=True, adaln_lora_dim=4) for _ in range(8)])
                self.extra_per_block_abs_pos_emb = False
                self.use_wan_fp32_strategy = False
                self.model_channels = 8
                self.pos_embedder = nn.Identity()

            def forward(self, x, emb, context, rope, lora):
                for block in self.blocks:
                    x = block(x, emb, context, rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=lora)
                return x
        self.net = Net().double().eval()
        self.x = torch.randn(2, 9, 4, 4, 8, dtype=torch.float64)
        self.emb = torch.randn(2, 9, 8, dtype=torch.float64)
        self.context = torch.randn(2, 3, 8, dtype=torch.float64)
        self.lora = torch.randn(2, 9, 24, dtype=torch.float64)
        self.rope = torch.randn(144, 1, 1, 4, dtype=torch.float64)

    def run_net(self):
        return self.net(self.x, self.emb, self.context, self.rope, self.lora)

    def test_ragged_body_matches_exact_upstream_rectangular_body(self):
        # Repeating the nine embedding values for the CPU reference is algebraic
        # equivalence only; production computes the nine projections once.
        for compression in (.5, .75):
            layout = oracle.FixedLayout.build((4, 4), compression)
            packed = oracle.merge_slots(self.x, layout)
            index = torch.tensor(layout.slot_ids)
            rope = oracle.centroid_rope(self.rope, layout)
            block = self.net.blocks[2]
            expanded_emb = self.emb.index_select(1, index)
            expanded_lora = self.lora.index_select(1, index)
            expected = block(packed[:, :, None, None], expanded_emb, self.context,
                             rope_emb_L_1_1_D=rope, adaln_lora_B_T_3D=expanded_lora)[:, :, 0, 0]
            actual = oracle._packed_block_forward(block, packed, self.emb, self.context, rope, self.lora, index)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_region_merge_restore_once_full_output_and_native_hooks_preserved(self):
        plan = oracle.FixedVisualOracle(self.net, .5, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
        hooks = []
        handle = self.net.blocks[3].register_forward_pre_hook(lambda module, args: hooks.append(tuple(args[0].shape)))
        with patch.object(oracle, "merge_slots", wraps=oracle.merge_slots) as merge, patch.object(oracle, "restore_slots", wraps=oracle.restore_slots) as restore:
            with plan:
                actual = self.run_net()
            self.assertEqual(merge.call_count, 1)
            self.assertEqual(restore.call_count, 1)
        handle.remove()
        self.assertEqual(actual.shape, self.x.shape)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(hooks, [(2, 1, 1, 112, 8)])
        for index, block in enumerate(self.net.blocks):
            expected_length = 112 if 2 <= index < 6 else 144
            self.assertEqual(block.self_attn.lengths[-1], expected_length)

    def test_disabled_and_zero_compression_bitwise_native(self):
        expected = self.run_net()
        for compression, enabled in ((.5, False), (0, True)):
            plan = oracle.FixedVisualOracle(self.net, compression, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
            plan.set_enabled(enabled)
            with plan:
                actual = self.run_net()
            self.assertTrue(torch.equal(actual, expected))

    def test_reusable_install_close_and_non_nested_plans(self):
        originals = [block.forward for block in self.net.blocks]
        first = oracle.FixedVisualOracle(self.net, .5, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
        second = oracle.FixedVisualOracle(self.net, .75, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
        for plan in (first, second, first):
            with plan:
                actual = self.run_net()
                self.assertEqual(actual.shape, self.x.shape)
            self.assertEqual([block.forward for block in self.net.blocks], originals)
        with first:
            with self.assertRaises(RuntimeError):
                second.install()
        self.assertFalse(second.installed)

    def test_exception_context_restores_original_methods(self):
        originals = [block.forward for block in self.net.blocks]
        plan = oracle.FixedVisualOracle(self.net, .5, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with plan:
                raise RuntimeError("fixture failure")
        self.assertEqual([block.forward for block in self.net.blocks], originals)

    def test_validation_guards_and_metadata(self):
        self.net.blocks[2].cp_size = 2
        with self.assertRaises(ValueError):
            oracle.FixedVisualOracle(self.net, .5, 2, 6, grid=(4, 4))
        self.net.blocks[2].cp_size = None
        plan = oracle.FixedVisualOracle(self.net, .75, 2, 6, grid=(4, 4))
        with self.assertRaises(RuntimeError):
            plan.install()
        plan.prepare(full_rope=self.rope)
        with plan:
            with self.assertRaises(ValueError):
                self.net.blocks[2](self.x[:, :8], self.emb, self.context)
        info = plan.metadata()
        self.assertEqual(info["slot_counts_inside_region"], [16, 16, 4, 4, 16, 16, 4, 4, 16])
        self.assertFalse(info["current_high_frequency_residual_retained"])
        self.assertIsNone(info["attention_mask"])

    def test_shared_timestep_and_no_lora_mode(self):
        self.emb = self.emb[:, :1]
        self.lora = self.lora[:, :1]
        plan = oracle.FixedVisualOracle(self.net, .5, 2, 6, grid=(4, 4)).prepare(full_rope=self.rope)
        with plan:
            self.assertTrue(torch.isfinite(self.run_net()).all())
        for block in self.net.blocks:
            block.use_adaln_lora = False
        with plan:
            self.assertTrue(torch.isfinite(self.run_net()).all())

    def test_shared_full_rope_cache_returns_same_angles_and_restores(self):
        original = self.net.pos_embedder.forward
        with oracle.CachedCosmosRoPE(self.net, self.rope, grid=(4, 4)) as cache:
            actual = self.net.pos_embedder(self.x, fps=torch.tensor([20]))
            self.assertEqual(actual.data_ptr(), cache.full_rope.data_ptr())
            self.assertTrue(torch.equal(actual, self.rope))
            with self.assertRaises(ValueError):
                self.net.pos_embedder(self.x[:, :8])
        self.assertEqual(self.net.pos_embedder.forward, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-source")
    args, remaining = parser.parse_known_args()
    MODEL_SOURCE = args.model_source
    unittest.main(argv=[__file__, *remaining])
