"""CPU contract fixtures plus opt-in CUDA numerical tests (no CUDA by default)."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import cosmos_dynamic_attention as attention


class AttentionContractTests(unittest.TestCase):
    def tensors(self, batch=2, tokens=17, heads=2, dim=32):
        return [torch.zeros(batch, tokens, heads, dim, dtype=torch.bfloat16) for _ in range(3)]

    def test_bshd_contract_and_per_batch_bias(self):
        q, k, v = self.tensors()
        for bias in (None, torch.zeros(17), torch.zeros(2, 17)):
            self.assertEqual(attention.validate_contract(q, k, v, bias), (2, 17, 2, 32))

    def test_reject_unsupported_dtype_shape_gradient(self):
        q, k, v = self.tensors()
        for bias in (torch.zeros(2, 1, 17), torch.zeros(18), torch.zeros(17, dtype=torch.bfloat16)):
            with self.assertRaises(ValueError): attention.validate_contract(q, k, v, bias)
        with self.assertRaises(ValueError): attention.validate_contract(q.float(), k.float(), v.float())
        with self.assertRaises(ValueError): attention.validate_contract(q[:, :-1], k, v)
        with self.assertRaises(ValueError): attention.validate_contract(q[..., ::2], k[..., ::2], v[..., ::2])
        with self.assertRaises(ValueError): attention.validate_contract(q.requires_grad_(), k, v)
        with torch.no_grad(): attention.validate_contract(q, k, v)

    def test_no_silent_cpu_fallback(self):
        q, k, v = self.tensors()
        with self.assertRaisesRegex(RuntimeError, "no silent reference fallback"):
            attention.triton_mass_attention(q, k, v)

    def test_module_replaces_bias_by_identity_without_copy(self):
        bias = torch.zeros(17)
        op = attention.TritonMassAttentionOp(bias)
        self.assertIs(op.log_s, bias)
        other = torch.ones(2, 17)
        self.assertIs(op.replace_bias_(other), op)
        self.assertIs(op.log_s, other)
        self.assertEqual(op.state_dict(), {})
        with patch.object(attention, "triton_mass_attention", return_value="result") as kernel:
            q, k, v = self.tensors()
            self.assertEqual(op(q, k, v), "result")
            self.assertIs(kernel.call_args.args[3], other)
        op.replace_bias_(None)
        self.assertIsNone(op.log_s)

    def test_config_and_metadata_truthful(self):
        for args in ((1, 64), (64, 16), (64, 64, 3), (64, 64, 4, 9)):
            with self.assertRaises(ValueError): attention.AttentionConfig(*args)
        info = attention.TritonMassAttentionOp(torch.zeros(17)).metadata()
        for key in ("backward_supported", "materializes_dense_mask", "materializes_dense_scores", "torch_compile_required"):
            self.assertFalse(info[key])
        self.assertEqual(info["bias_domain"], "natural_log")
        self.assertEqual(info["primed_shapes"], [])
        with self.assertRaises(ValueError): attention.TritonMassAttentionOp(torch.ones(17, dtype=torch.int32))
        with self.assertRaises(ValueError): attention.TritonMassAttentionOp().set_context_parallel_group(object())

    def test_no_hot_sync_reflection_or_feature_float_conversion(self):
        tree = ast.parse(Path(attention.__file__).read_text())
        prohibited = {"bind", "apply_defaults", "equal", "nonzero", "float", "item", "cpu", "numpy", "synchronize"}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("forward", "triton_mass_attention", "validate_contract", "replace_bias_", "set_log_s"):
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                        self.assertNotIn(call.func.attr, prohibited, (node.name, call.lineno))


@unittest.skipUnless(os.environ.get("COSMOS_RUN_CUDA_ATTENTION_TESTS") == "1", "explicit GPU scheduling required")
class AttentionCudaTests(unittest.TestCase):
    def test_bias_nondivisible_shapes_strided_and_batches(self):
        torch.manual_seed(173)
        for tokens, batch, dtype in ((17, 1, torch.bfloat16), (400, 2, torch.bfloat16),
                                     (599, 2, torch.bfloat16), (786, 1, torch.float16)):
            q, k, v = [torch.randn(batch, tokens, 2, 128, device="cuda", dtype=dtype) for _ in range(3)]
            log_s = torch.arange(batch * tokens, device="cuda").remainder(49).add(1).float().log().view(batch, tokens)
            for bias in (None, log_s[0], log_s):
                actual = attention.triton_mass_attention(q, k, v, bias)
                mask = None if bias is None else bias.view(batch if bias.ndim == 2 else 1, 1, 1, tokens)
                with sdpa_kernel(SDPBackend.MATH):
                    expected = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                        v.transpose(1, 2), attn_mask=mask).transpose(1, 2).reshape(batch, tokens, -1)
                torch.testing.assert_close(actual, expected, atol=.008, rtol=.015)
            # Non-contiguous sequence stride with contiguous head dimension.
            qs, ks, vs = [x[:, ::2] for x in (q, k, v)]
            actual = attention.triton_mass_attention(qs, ks, vs)
            expected = F.scaled_dot_product_attention(qs.transpose(1, 2), ks.transpose(1, 2),
                vs.transpose(1, 2)).transpose(1, 2).reshape(batch, qs.shape[1], -1)
            torch.testing.assert_close(actual, expected, atol=.008, rtol=.015)

    def test_proportional_mass_matches_expanded_identical_keys(self):
        torch.manual_seed(174)
        q, k, v = [torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        masses = torch.arange(32, device="cuda").remainder(7).add(1)
        actual = attention.triton_mass_attention(q, k, v, masses.float().log())
        repeats = torch.repeat_interleave(torch.arange(32, device="cuda"), masses)
        expected = F.scaled_dot_product_attention(q.transpose(1, 2), k.index_select(1, repeats).transpose(1, 2),
            v.index_select(1, repeats).transpose(1, 2)).transpose(1, 2).reshape(1, 32, -1)
        torch.testing.assert_close(actual, expected, atol=.008, rtol=.015)


if __name__ == "__main__":
    unittest.main()
