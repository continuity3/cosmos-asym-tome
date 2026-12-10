"""Validation-only attention provenance for the fixed Cosmos Oracle.

Nothing in this module installs permanent hooks. Configuration inspection and
the optional Kineto invocation must finish before clean wall-clock sampling.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import inspect
from pathlib import Path


AUDITED_FILES = {
    "a2a_cp.py": "4cd47d70281919b706e32f4732bbd127d0fa6f94e075818eeb2e20936aa439b0",
    "attention.py": "9879fc59c62b4b5a958ebaf8588da1402ee48ddfe7df1979ad986d8a56a34d91",
}
_PREFIX = "cosmos_oracle_validation/self_attn/"
_FUSED_SDPA = {
    "aten::_scaled_dot_product_flash_attention",
    "aten::_scaled_dot_product_efficient_attention",
    "aten::_scaled_dot_product_cudnn_attention",
}
_AUDITED_OPS = (
    "aten::nonzero", "aten::equal", "aten::_local_scalar_dense", "aten::item",
    "aten::to", "aten::_to_copy", "aten::type_as",
)


def unwrap_block(block):
    seen = set()
    while hasattr(block, "_checkpoint_wrapped_module") and id(block) not in seen:
        seen.add(id(block))
        block = block._checkpoint_wrapped_module
    return block


def snapshot_hooks(net):
    """Inventory existing hooks without changing or guessing their purpose."""
    rows = []
    for name, module in net.named_modules():
        forward = len(getattr(module, "_forward_hooks", {}))
        pre = len(getattr(module, "_forward_pre_hooks", {}))
        if forward or pre:
            rows.append({"module": name, "forward_hooks": forward, "forward_pre_hooks": pre})
    return {
        "total_forward_hooks": sum(row["forward_hooks"] for row in rows),
        "total_forward_pre_hooks": sum(row["forward_pre_hooks"] for row in rows),
        "modules": rows,
        "observation_only": True,
    }


def _operator_contract(attention):
    op = attention.attn_op
    kind = type(op)
    row = {
        "backend": getattr(attention, "backend", None),
        "operator_class": kind.__module__ + "." + kind.__name__,
        "attn_mask_type": getattr(op, "attn_mask_type", None),
        "no_mask_configuration_verified": False,
    }
    if row["backend"] == "transformer_engine":
        row["no_mask_configuration_verified"] = (
            kind.__name__ == "DotProductAttention"
            and kind.__module__.startswith("transformer_engine.pytorch.")
            and row["attn_mask_type"] == "no_mask"
        )
    elif row["backend"] == "minimal_a2a":
        # No CUDA allocations; module identities/defaults and files are checked
        # once outside timing. A label alone does not prove the local path.
        try:
            import torch.distributed as dist
            from cosmos_policy._src.predict2.networks import a2a_cp
            from cosmos_policy._src.predict2.networks.attention import attention as local_attention
            hashes = {}
            for function in (a2a_cp.DistributedAttention.forward, local_attention):
                source = Path(inspect.getsourcefile(function))
                hashes[source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            expected = {"q_lens": None, "k_lens": None, "dropout_p": 0.0,
                        "softmax_scale": None, "q_scale": None, "causal": False}
            parameters = inspect.signature(local_attention).parameters
            defaults = {key: parameters[key].default for key in expected}
            pg = getattr(op, "pg", "missing")
            size = None if pg is None else dist.get_world_size(pg)
            direct = pg is None or size == 1
            row.update(
                source_sha256=hashes,
                source_hashes_match_audit=hashes == AUDITED_FILES,
                exact_minimal_a2a_class=kind is a2a_cp.MinimalA2AAttnOp,
                exact_forward_method=getattr(op.forward, "__func__", None) is a2a_cp.MinimalA2AAttnOp.forward,
                exact_local_attention_function=getattr(op, "local_attn", None) is local_attention,
                local_defaults=defaults,
                local_dtype=str(parameters["dtype"].default),
                process_group_is_none=pg is None,
                process_group_world_size=size,
                direct_local_path_verified=direct,
            )
            row["no_mask_configuration_verified"] = all((
                row["source_hashes_match_audit"], row["exact_minimal_a2a_class"],
                row["exact_forward_method"], row["exact_local_attention_function"],
                defaults == expected, row["local_dtype"] == "torch.bfloat16", direct,
            ))
        except Exception as exc:
            row["unsupported_reason"] = type(exc).__name__ + ": " + str(exc)
    else:
        row["unsupported_reason"] = "Backend is outside the pinned dense no-mask implementations"
    return row


def describe_no_mask_backend(net):
    """Describe configuration, not actual fused-kernel dispatch evidence."""
    rows = []
    for index, wrapped in enumerate(net.blocks):
        block = unwrap_block(wrapped)
        for role in ("self_attn", "cross_attn"):
            attention = getattr(block, role, None)
            if attention is not None:
                rows.append({"block_index": index, "role": role, **_operator_contract(attention)})
    self_rows = [row for row in rows if row["role"] == "self_attn"]
    return {
        "all_self_attention_no_mask": bool(self_rows) and all(row["no_mask_configuration_verified"] for row in self_rows),
        "all_attention_no_mask": bool(rows) and all(row["no_mask_configuration_verified"] for row in rows),
        "operators": rows,
        "configuration_only": True,
        "actual_fused_dispatch_requires_profiler": True,
    }


def _gpu_time(event):
    return float(getattr(event, "device_time_total", 0.0)
                 or getattr(event, "cuda_time_total", 0.0) or 0.0)


def _fused_kernel_name(name):
    name = name.lower()
    return any(marker in name for marker in (
        "flash_fwd", "flash_attn", "fmha", "cudnn::eng", "cudnn_attention",
        "fused_attn", "fusedattn",
    ))


def summarize_fused_events(events, *, expected_layers=None):
    """Pure CPU parser requiring per-self-attention GPU activity attribution.

    PyTorch 2.9 emits CUDA annotations with record_function names too. Only CPU
    ranges own operator ancestry, so counting both would double invocation counts.
    """
    events = list(events)
    ranges = {id(event): event for event in events
              if str(getattr(event, "device_type", "DeviceType.CPU")) == "DeviceType.CPU"
              and str(event.name).startswith(_PREFIX)}
    evidence = {key: {"fused_ops": [], "kernel_names": set(), "counts": Counter(), "math_ops": []}
                for key in ranges}
    global_gpu = set()
    global_counts = Counter()
    for event in events:
        name = str(event.name)
        if str(getattr(event, "device_type", "")) == "DeviceType.CUDA":
            global_gpu.add(name)
        if name in _AUDITED_OPS:
            global_counts[name] += 1
        parent = getattr(event, "cpu_parent", None)
        while parent is not None and id(parent) not in ranges:
            parent = getattr(parent, "cpu_parent", None)
        if parent is None:
            continue
        row = evidence[id(parent)]
        if name in _AUDITED_OPS:
            row["counts"][name] += 1
        kernels = getattr(event, "kernels", ()) or ()
        for kernel in kernels:
            row["kernel_names"].add(str(getattr(kernel, "name", kernel)))
        if "_scaled_dot_product_attention_math" in name:
            row["math_ops"].append(name)
        # SDPA operator names with measured GPU activity, or a TE fused operator
        # with an actual recognized fused GPU kernel, provide dispatch evidence.
        if name in _FUSED_SDPA:
            if _gpu_time(event) > 0 or kernels:
                row["fused_ops"].append(name)
        elif ("FusedAttn" in name or "fused_attn" in name) and (_gpu_time(event) > 0 or kernels):
            row["fused_ops"].append(name)
    layer_ids = sorted(set(int(event.name.rsplit("/", 1)[-1]) for event in ranges.values()))
    expected = layer_ids if expected_layers is None else list(expected_layers)
    per_layer = {}
    for index in expected:
        selected = [evidence[key] for key, event in ranges.items() if event.name == _PREFIX + str(index)]
        per_layer[str(index)] = {
            "range_count": len(selected),
            "verified_range_count": sum(bool(row["fused_ops"]) and not row["math_ops"] for row in selected),
            "accepted_operator_names": sorted({op for row in selected for op in row["fused_ops"]}),
            "gpu_kernel_names": sorted({name for row in selected for name in row["kernel_names"]}),
            "recognized_fused_kernel_names": sorted({name for row in selected for name in row["kernel_names"] if _fused_kernel_name(name)}),
            "math_fallback_count": sum(len(row["math_ops"]) for row in selected),
            "operation_counts": {op: sum(row["counts"][op] for row in selected) for op in _AUDITED_OPS},
        }
    invocation_counts = {row["range_count"] for row in per_layer.values()}
    verified = bool(per_layer) and invocation_counts != {0} and len(invocation_counts) == 1 and all(
        row["range_count"] == row["verified_range_count"] for row in per_layer.values())
    return {
        "actual_fused_kernel_verified": verified,
        "observed_self_attention_range_count": len(ranges),
        "observed_calls_per_layer": next(iter(invocation_counts)) if len(invocation_counts) == 1 else None,
        "per_layer": per_layer,
        "global_cuda_kernel_names": sorted(global_gpu),
        "global_operation_counts": {name: global_counts[name] for name in _AUDITED_OPS},
        "attribution": "GPU-active fused operator must descend from the actual self_attn.attn_op CPU record_function range",
        "range_count_scope": "CPU ranges only; duplicate CUDA annotations excluded",
        "operation_count_scope": "Per-layer counts cover self-attention operator only; global counts include unchanged upstream policy operations",
        "verification_only": True,
        "included_in_wall_clock_timing": False,
    }


def profile_fused_call(call, net=None, *, device=None, trace_path=None):
    """Return (unchanged result, evidence) for one separate validation invocation.

    ``net`` is required for fail-closed self-attention attribution. Its operator
    forward methods are restored even when the call raises. No module hooks are
    installed, and no profile wrapper survives into the clean timing loop.
    """
    import torch
    if net is None:
        raise ValueError("net is required for self-attention-attributed fused kernel verification")
    if not torch.cuda.is_available():
        raise RuntimeError("Actual fused-kernel verification requires CUDA")
    originals = []
    indices = []
    invocations = {}
    hooks_before = snapshot_hooks(net)
    try:
        for index, wrapped in enumerate(net.blocks):
            block = unwrap_block(wrapped)
            op = block.self_attn.attn_op
            original = op.forward
            had = "forward" in op.__dict__
            prior = op.__dict__.get("forward")
            def forward(*args, _original=original, _index=index, **kwargs):
                signature = (
                    tuple(tuple(value.shape) for value in args[:3]),
                    tuple(str(value.dtype) for value in args[:3]),
                    len(args), tuple(sorted(kwargs)),
                )
                invocations.setdefault(_index, Counter())[signature] += 1
                with torch.profiler.record_function(_PREFIX + str(_index)):
                    return _original(*args, **kwargs)
            originals.append((op, had, prior))
            indices.append(index)
            op.forward = forward
        torch.cuda.synchronize(device)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, profile_memory=False, with_stack=False,
        ) as profile:
            result = call()
            torch.cuda.synchronize(device)
        report = summarize_fused_events(profile.events(), expected_layers=indices)
        report["observed_operator_invocations"] = {
            str(index): [{"qkv_shapes": [list(shape) for shape in signature[0]],
                          "qkv_dtypes": list(signature[1]),
                          "positional_argument_count": signature[2],
                          "keyword_argument_names": list(signature[3]), "count": count}
                         for signature, count in variants.items()]
            for index, variants in invocations.items()
        }
        report["actual_bf16_no_mask_invocations_verified"] = bool(invocations) and all(
            signature[1] == ("torch.bfloat16",) * 3 and signature[2:] == (3, ())
            for variants in invocations.values() for signature in variants
        )
        report["hooks_before"] = hooks_before
        if trace_path is not None:
            profile.export_chrome_trace(str(trace_path))
            report["trace_path"] = str(trace_path)
    finally:
        for op, had, prior in reversed(originals):
            if had:
                op.forward = prior
            else:
                delattr(op, "forward")
    report["hooks_after"] = snapshot_hooks(net)
    report["hook_inventory_unchanged"] = report["hooks_after"] == hooks_before
    return result, report
