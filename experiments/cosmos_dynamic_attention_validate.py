"""Scheduled CUDA-only correctness/tuning/ABAB microbenchmark in native Cosmos.

This measures attention calls, not a complete DiT or policy. It compares biased
Triton with unmodified TE no-mask attention and separately proves numerical
agreement with FP32-bias SDPA. No result is inferred from nominal FLOP counts.
Run only after the experiment coordinator has reserved the GPU.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from cosmos_dynamic_attention import (
    AttentionConfig, DEFAULT_CONFIG, TUNING_CONFIGS, TritonMassAttentionOp,
    triton_mass_attention)


def audit():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    return dict(unix_time=time.time(), compute_processes=result.stdout.strip().splitlines())


def time_scope(operation, q, k, v, layers):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(q.device)
    wall_start = time.perf_counter()
    start.record()
    for _ in range(layers): operation(q, k, v)
    end.record()
    end.synchronize()
    return dict(cuda_ms=float(start.elapsed_time(end)), wall_ms=(time.perf_counter() - wall_start) * 1000)


def errors(actual, expected):
    difference = actual.float() - expected.float()
    return dict(max_abs=float(difference.abs().max()), rmse=float(difference.square().mean().sqrt()),
                expected_abs_max=float(expected.float().abs().max()), finite=bool(torch.isfinite(actual).all()))


def dense(q, k, v, bias=None):
    if bias is not None:
        bias = bias.view(q.shape[0] if bias.ndim == 2 else 1, 1, 1, q.shape[1])
    # Reference only: the existing cuDNN fused backend can reject FP32 additive
    # bias with BF16 QKV. Explicit MATH permits an unquantized FP32 log-mass
    # oracle; it is excluded from all native-vs-Triton latency measurements.
    with sdpa_kernel(SDPBackend.MATH):
        result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=bias, dropout_p=0., is_causal=False)
    return result.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


def compare_numerics(q, k, v, bias, native, config):
    with torch.inference_mode():
        biased = triton_mass_attention(q, k, v, bias, config=config)
        expected = dense(q, k, v, bias)
        unbiassed = triton_mass_attention(q, k, v, config=config)
        native_result = native(q, k, v)
        dense_unbiased = dense(q, k, v)
        # Tight BF16 absolute/RMSE checks cover tail keys and per-batch masses.
        torch.testing.assert_close(biased, expected, rtol=.015, atol=.008)
        torch.testing.assert_close(unbiassed, dense_unbiased, rtol=.015, atol=.008)
        torch.testing.assert_close(native_result, dense_unbiased, rtol=.02, atol=.012)
        return dict(triton_bias_vs_sdpa_fp32_bias=errors(biased, expected),
            triton_no_bias_vs_sdpa_no_bias=errors(unbiassed, dense_unbiased),
            native_te_no_mask_vs_sdpa_no_bias=errors(native_result, dense_unbiased),
            rtol=.015, atol=.008, passed=True)


def tune(q, k, v, bias, *, samples):
    trials = []
    for config in TUNING_CONFIGS:
        trial = dict(config=asdict(config))
        try:
            operation = TritonMassAttentionOp(bias, config=config)
            for _ in range(3): operation(q, k, v)
            torch.cuda.synchronize()
            # Numerical validation is mandatory for every configuration before
            # timing it, preventing fastest-but-incorrect kernel selection.
            torch.testing.assert_close(operation(q, k, v), dense(q, k, v, bias), rtol=.015, atol=.008)
            values = [time_scope(operation, q, k, v, 24)["cuda_ms"] for _ in range(samples)]
            trial.update(valid=True, cuda_ms_24_calls=values, mean_ms=statistics.mean(values))
        except Exception as error:
            trial.update(valid=False, error_type=type(error).__name__, error=str(error))
        trials.append(trial)
    valid = [trial for trial in trials if trial["valid"]]
    if not valid:
        raise RuntimeError("no numerically valid compiled attention configuration: " + json.dumps(trials))
    winner = min(valid, key=lambda trial: trial["mean_ms"])
    return AttentionConfig(**winner["config"]), trials


def run(args):
    from transformer_engine.pytorch.attention import DotProductAttention
    import triton
    audit_before = audit()
    torch.manual_seed(args.seed)
    results = dict(schema="cosmos_dynamic_attention_cuda_validation_v1", status="running", seed=args.seed,
        scope="synthetic BSHD attention only; not full DiT or policy performance", warmup_per_arm=args.warmup,
        formal_pairs=args.samples, attention_calls_per_scope=args.layers,
        order="native,triton repeated (ABAB adjacent pairs)",
        biased_reference="SDPA with FP32 1D natural-log per-key mask", native_reference="TE no_mask, no bias",
        runtime=dict(torch=torch.__version__, triton=triton.__version__, device=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()), pid=os.getpid()),
        source_sha256={Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "cosmos_dynamic_attention.py": hashlib.sha256(Path(__file__).with_name("cosmos_dynamic_attention.py").read_bytes()).hexdigest()},
        gpu_audit_before=audit_before, cases=[])
    with torch.inference_mode():
        for batch in args.batches:
            for tokens in args.tokens:
                q, k, v = [torch.randn(batch, tokens, args.heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
                # Unequal mass and unequal batch masses exercise the two-stride
                # interface; values cover singleton to aggressively pooled keys.
                masses = torch.arange(batch * tokens, device="cuda").remainder(196).add(1).view(batch, tokens)
                bias = masses.float().log()
                native = DotProductAttention(args.heads, 128, num_gqa_groups=args.heads,
                    attention_dropout=0, qkv_format="bshd", attn_mask_type="no_mask").eval()
                if args.tune:
                    config, tuning = tune(q, k, v, bias, samples=args.tune_samples)
                else:
                    config, tuning = DEFAULT_CONFIG, []
                case = dict(batch=batch, tokens=tokens, heads=args.heads, head_dim=128,
                    dtype="bfloat16", selected_config=asdict(config), tuning=tuning,
                    numerical=compare_numerics(q, k, v, bias, native, config))
                # Also test large normalized dot-product magnitudes, independent
                # of nominal random-normal data and mixed per-batch mass bias.
                case["high_logit_numerical"] = compare_numerics(q * 3, k * 3, v, bias, native, config)
                operation = TritonMassAttentionOp(bias, config=config)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                allocated_before = torch.cuda.memory_allocated()
                memory_output = operation(q, k, v)
                torch.cuda.synchronize()
                peak_delta = torch.cuda.max_memory_allocated() - allocated_before
                del memory_output
                for _ in range(args.warmup):
                    for fn in (native, operation):
                        for _ in range(args.layers): fn(q, k, v)
                torch.cuda.synchronize()
                pairs = []
                for index in range(args.samples):
                    order = ("native_te_no_mask", "triton_log_s")
                    pair = dict(index=index, order=list(order))
                    for arm in order:
                        pair[arm] = time_scope(native if arm == "native_te_no_mask" else operation, q, k, v, args.layers)
                    pairs.append(pair)
                native_mean = statistics.mean(pair["native_te_no_mask"]["cuda_ms"] for pair in pairs)
                triton_mean = statistics.mean(pair["triton_log_s"]["cuda_ms"] for pair in pairs)
                case.update(raw_pairs=pairs, native_mean_ms=native_mean, triton_mean_ms=triton_mean,
                    triton_over_native_ratio=triton_mean / native_mean,
                    within_10_percent_of_native=triton_mean <= 1.10 * native_mean,
                    speedup_native_over_triton=native_mean / triton_mean,
                    log_mass_storage_bytes=bias.numel() * bias.element_size(),
                    output_storage_bytes=q.numel() * q.element_size(),
                    measured_peak_torch_allocation_delta_bytes=peak_delta,
                    dense_mask_or_score_storage_bytes=0)
                results["cases"].append(case)
    results.update(status="complete", gpu_audit_after=audit())
    return results


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--gpu-reserved", action="store_true", help="explicit coordinator scheduling acknowledgement")
    parser.add_argument("--tokens", nargs="+", type=int, default=[400, 599, 786, 900])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--tune-samples", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.gpu_reserved:
        parser.error("GPU execution requires coordinator scheduling acknowledgement --gpu-reserved")
    if min(args.tokens + args.batches + [args.heads, args.layers, args.warmup, args.samples, args.tune_samples]) < 1:
        parser.error("positive dimensions and sample counts required")
    if args.output.exists():
        parser.error("output already exists; prior evidence will not be overwritten")
    results = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(dict(output=str(args.output), status=results["status"],
        cases=[dict(batch=x["batch"], tokens=x["tokens"], config=x["selected_config"],
            ratio=x["triton_over_native_ratio"], native_ms=x["native_mean_ms"], triton_ms=x["triton_mean_ms"])
            for x in results["cases"]]), indent=2))


if __name__ == "__main__":
    main()
