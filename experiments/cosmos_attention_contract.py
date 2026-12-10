"""Observed, source-pinned dense-attention contract; never changes the operator."""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

AUDITED_FILES = {
    "a2a_cp.py": "4cd47d70281919b706e32f4732bbd127d0fa6f94e075818eeb2e20936aa439b0",
    "attention.py": "9879fc59c62b4b5a958ebaf8588da1402ee48ddfe7df1979ad986d8a56a34d91",
}


def validate_recorded_minimal_contract(contract):
    """Validate serialized invocation evidence before consuming its maps."""
    required = ("dense_no_mask_supported", "source_hashes_match_audit", "exact_minimal_a2a_class",
        "exact_local_attention_function", "exact_forward_method", "dense_local_defaults_verified",
        "input_dtype_cast_is_identity", "direct_local_path_verified")
    defaults = {"q_lens":None,"k_lens":None,"dropout_p":0.0,"softmax_scale":None,"q_scale":None,"causal":False}
    if (not isinstance(contract,dict) or any(contract.get(name) is not True for name in required)
            or contract.get("backend") != "minimal_a2a"
            or contract.get("operator_class") != "cosmos_policy._src.predict2.networks.a2a_cp.MinimalA2AAttnOp"
            or contract.get("local_attention_function") != "cosmos_policy._src.predict2.networks.attention.attention"
            or contract.get("source_sha256") != AUDITED_FILES
            or contract.get("observation_point") != "actual attn_op forward_pre_hook"
            or type(contract.get("observed_positional_argument_count")) is not int
            or contract["observed_positional_argument_count"] != 3
            or contract.get("observed_keyword_arguments") != []
            or contract.get("observed_local_defaults") != defaults
            or contract.get("local_attention_dtype") != "torch.bfloat16"
            or contract.get("operator_input_qk_dtypes") != ["torch.bfloat16","torch.bfloat16"]):
        raise ValueError("Recorded MinimalA2A dense attention contract is incomplete or unsupported")
    none,size = contract.get("process_group_is_none"),contract.get("process_group_world_size")
    if not ((none is True and size is None) or (none is False and type(size) is int and size == 1)):
        raise ValueError("Recorded MinimalA2A process group does not prove the direct local path")


def observed_attention_contract(attention, inputs, kwargs):
    """Call from the actual operator pre-hook, with its observed Q/K/V call.

    The minimal_a2a case is intentionally exact-class and fail-closed. A pg of
    None takes the upstream direct local path even if a global group exists.
    A non-None pg is supported only when its own observed world size is one.
    """
    op = attention.attn_op
    kind = type(op)
    result = {"backend": getattr(attention, "backend", None),
              "operator_class": kind.__module__ + "." + kind.__name__,
              "attn_mask_type": getattr(op, "attn_mask_type", None),
              "observation_point": "actual attn_op forward_pre_hook",
              "observed_positional_argument_count": len(inputs),
              "observed_keyword_arguments": sorted(kwargs),
              "dense_no_mask_supported": False}
    if len(inputs) != 3 or kwargs:
        result["unsupported_reason"] = "Operator received non-default positional/keyword arguments"
        return result
    if result["backend"] == "transformer_engine":
        # Preserve the existing TE contract; the actual call has no extra mask.
        result["dense_no_mask_supported"] = (kind.__name__ == "DotProductAttention"
            and kind.__module__.startswith("transformer_engine.pytorch.")
            and result["attn_mask_type"] == "no_mask")
        return result
    if result["backend"] != "minimal_a2a":
        result["unsupported_reason"] = "Backend is outside the audited dense implementations"
        return result
    try:
        import torch
        import torch.distributed as dist
        from cosmos_policy._src.predict2.networks import a2a_cp
        from cosmos_policy._src.predict2.networks.attention import attention as local_attention

        source_hashes = {}
        for function in (a2a_cp.DistributedAttention.forward, local_attention):
            path = Path(inspect.getsourcefile(function))
            source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["source_sha256"] = source_hashes
        result["source_hashes_match_audit"] = source_hashes == AUDITED_FILES
        result["exact_minimal_a2a_class"] = kind is a2a_cp.MinimalA2AAttnOp
        result["exact_local_attention_function"] = getattr(op, "local_attn", None) is local_attention
        result["exact_forward_method"] = getattr(op.forward, "__func__", None) is a2a_cp.MinimalA2AAttnOp.forward
        result["local_attention_function"] = local_attention.__module__ + "." + local_attention.__name__
        expected = {"q_lens": None, "k_lens": None, "dropout_p": 0.0,
                    "softmax_scale": None, "q_scale": None, "causal": False}
        signature = inspect.signature(local_attention)
        defaults = {name: signature.parameters[name].default for name in expected}
        result["observed_local_defaults"] = defaults
        result["dense_local_defaults_verified"] = defaults == expected
        # The upstream local function casts Q/K to its dtype default. Only
        # recompute from captured values when that cast is an identity.
        effective_dtype = signature.parameters["dtype"].default
        result["local_attention_dtype"] = str(effective_dtype)
        result["operator_input_qk_dtypes"] = [str(getattr(value,"dtype",None)) for value in inputs[:2]]
        result["input_dtype_cast_is_identity"] = (effective_dtype == torch.bfloat16
            and all(getattr(value,"dtype",None) == effective_dtype for value in inputs[:2]))
        pg = getattr(op, "pg", "missing")
        result["process_group_is_none"] = pg is None
        size = None if pg is None else dist.get_world_size(pg)
        result["process_group_world_size"] = size
        result["direct_local_path_verified"] = pg is None or size == 1
        result["torch_distributed_initialized"] = dist.is_initialized()
        result["mask"] = "none"
        result["scale"] = "1/sqrt(head_dim)"
        result["dropout_p"] = 0.0
        result["causal"] = False
        result["softmax_denominator"] = "all 9 semantic slots; all observed keys"
        result["dense_no_mask_supported"] = all(result[name] for name in (
            "source_hashes_match_audit", "exact_minimal_a2a_class", "exact_local_attention_function",
            "exact_forward_method", "dense_local_defaults_verified", "input_dtype_cast_is_identity", "direct_local_path_verified"))
        if not result["dense_no_mask_supported"]:
            result["unsupported_reason"] = "Observed MinimalA2A contract differs from the pinned single-rank dense implementation"
    except Exception as exc:
        result["unsupported_reason"] = "Dense contract inspection failed: " + type(exc).__name__ + ": " + str(exc)
    return result
