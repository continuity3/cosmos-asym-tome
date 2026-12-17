"""Exclusive RoboCasa first-observation benchmark after the accuracy campaign.

Call benchmark(lambda: get_action(...), model.net, fresh_directory) in the
official single-GPU worker. Do not install the refresh adapter in the caller.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch

METHODS = ("vanilla", "refresh")
WARMUP, REPEATS = 10, 50


def _check(test: bool, message: str) -> None:
    if not test:
        raise RuntimeError(message)


def _exclusive() -> None:
    """Reject overlap even when another compute process is idle."""
    pids = set(
        subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, timeout=15
        ).split()
    )
    _check(pids == {str(os.getpid())}, f"Cosmos benchmark GPU not exclusive: {sorted(pids)}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _counts(method: str, evidence: dict, schedule: dict, layers: int) -> dict:
    """Audit recorded TE dimensions and add the extra action-to-key score product."""
    coverage = evidence["coverage_contract"]
    _check(
        coverage["one_entry_per_step_block"]
        and coverage["observed_steps"] == 5
        and coverage["observed_blocks"] == layers
        and layers > 0,
        f"Coverage {coverage}",
    )
    active = (2156, 2156, 1808, 1808, 2156) if method == "refresh" else (2156,) * 5
    if method == "refresh":
        _check(
            schedule["pattern"] == "FFPPF"
            and schedule["calls"] == 5
            and schedule["score_layers"] == layers
            and schedule["score_step"] == 1
            and schedule["action_slot"] == 5
            and schedule["qkv"] == "native_full"
            and [(p["step"], p["A"], p["B"]) for p in schedule["partial"]]
            == [(2, 1808, 348), (3, 1808, 348)],
            f"Unexpected schedule {schedule}",
        )
    steps = [Counter(projections=0, self_attn=0, cross_attn=0, selector_qk=0) for _ in active]
    seen = Counter()
    for row in evidence["raw_ledger"]:
        i, layer = row["step_index"], row["block_index"]
        kind, n = row["op_kind"], row["matmul_flops"]
        if kind in ("linear", "fused_linear_pair"):
            steps[i]["projections"] += n
            suffix = ".".join(row["module_path"].split(".")[-2:])
            if (
                suffix
                in (
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.output_proj",
                    "cross_attn.q_proj",
                    "cross_attn.output_proj",
                    "mlp.layer1",
                    "mlp.layer2",
                )
                and layer is not None
            ):
                expected = (
                    2156
                    if suffix in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
                    else active[i]
                )
                _check(
                    math.prod(row["input_shape"][:-1]) == expected,
                    f"Projection extent mismatch {i}/{layer}/{suffix}",
                )
                seen[i, layer, suffix] += 1
        elif kind == "attention":
            op = row["attention_kind"]
            _check(
                op in ("self", "cross") and row["batch"] == 1 and row["query_tokens"] == active[i],
                f"Attention extent mismatch {i}/{layer}/{op}",
            )
            steps[i][op + "_attn"] += n
            seen[i, layer, op] += 1
            if op == "self":
                _check(row["key_tokens"] == 2156, "Missing full self-attention keys")
                if method == "refresh" and i == 1:
                    # Extra FP32 score calculation on the 196 action queries, over all 11 slots.
                    steps[i]["selector_qk"] += (
                        2 * 196 * row["key_tokens"] * row["query_heads"] * row["qk_head_dim"]
                    )
    for i in range(5):
        for layer in range(layers):
            for op in (
                "self",
                "cross",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.output_proj",
                "cross_attn.q_proj",
                "cross_attn.output_proj",
                "mlp.layer1",
                "mlp.layer2",
            ):
                _check(seen[i, layer, op] == 1, f"Missing/duplicate {i}/{layer}/{op}")
    totals = Counter()
    for step in steps:
        totals.update(step)
    total = sum(totals.values())
    _check(
        total - totals["selector_qk"] == evidence["totals"]["matmul_flops"],
        "Matrix ledger does not balance",
    )
    return dict(
        matmul_flops=total,
        matmul_tflops=total / 1e12,
        components=dict(totals),
        steps=[
            dict(step=i, queries=active[i], matmul_flops=sum(c.values()), **c)
            for i, c in enumerate(steps)
        ],
        schedule=schedule,
        coverage=coverage,
    )


def _summaries(rows: list[dict], flops: dict) -> list[dict]:
    """Use all 50 repeats, and the 48th sorted sample for the nearest-rank p95."""
    _check(len(rows) == len(METHODS) * (WARMUP + REPEATS), "Missing timing records")
    result = []
    for method in METHODS:
        sample = [r for r in rows if r["method"] == method and r["repeat"] >= 0]
        times = [r["ms"] for r in sample]
        _check(
            [r["repeat"] for r in sample] == list(range(REPEATS)) and min(times) > 0,
            "Bad repeat sequence",
        )
        result.append(
            dict(
                method=method,
                n=len(sample),
                mean_ms=statistics.mean(times),
                median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                peak_mib=max(r["peak_mib"] for r in sample),
                matmul_tflops=flops[method]["matmul_tflops"],
            )
        )
    for row in result:
        row["speedup"] = result[0]["mean_ms"] / row["mean_ms"]
        row["flops_speedup"] = result[0]["matmul_tflops"] / row["matmul_tflops"]
    return result


def benchmark(fn: Callable[[], dict], net: torch.nn.Module, out: Path) -> None:
    """Time one raw get_action request per call. Write benchmark.json last on success."""
    import numpy as np
    import torch

    from atm_refresh.cosmos import cosmos_flops_observer as obs
    from atm_refresh.cosmos.policy_refresh import Refresh

    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for name in (
        "benchmark.json",
        "summary.csv",
        "timing.csv",
        "flops_vanilla.json",
        "flops_refresh.json",
    ):
        if (out / name).exists():
            raise FileExistsError(out / name)
    _check(torch.cuda.device_count() == 1, "Select exactly one visible CUDA device")
    _check(not net.training, "Cosmos model must be in eval mode")
    _exclusive()
    before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )

    def restore() -> None:
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.set_rng_state(before[2])
        torch.cuda.set_rng_state_all(before[3])

    def digest(result: dict) -> str:
        action = np.asarray(result["actions"])
        _check(action.shape == (32, 7) and bool(np.isfinite(action).all()), "Invalid action chunk")
        return hashlib.sha256(action.tobytes()).hexdigest()

    signatures: dict[str, str] = {}
    rows: list[dict] = []
    flops: dict[str, dict] = {}
    try:
        # The observer is not installed in any warm-up or measured repetition.
        for repeat in range(-WARMUP, REPEATS):
            order = METHODS if repeat % 2 == 0 else METHODS[::-1]
            for position, method in enumerate(order):
                _exclusive()
                restore()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter_ns()
                with Refresh(net, "refresh") if method == "refresh" else nullcontext():
                    result = fn()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) * 1e-6
                peak = torch.cuda.max_memory_allocated() / 2**20
                key = digest(result)
                del result
                _check(
                    signatures.setdefault(method, key) == key,
                    f"Action hash changed for {method} at repeat {repeat}",
                )
                rows.append(
                    dict(
                        repeat=repeat,
                        method=method,
                        ms=elapsed,
                        peak_mib=peak,
                        action_hash=key,
                        position=position,
                        warmup=int(repeat < 0),
                    )
                )
            _write_csv(out / "timing.csv", rows)
        for method in METHODS:
            _exclusive()
            restore()
            with Refresh(net, "refresh") if method == "refresh" else nullcontext() as state:
                with obs.CosmosFlopsObserver(
                    net, capture_tensors=False, expected_steps=5, expected_blocks=len(net.blocks)
                ) as recorder:
                    result = fn()
                    torch.cuda.synchronize()
                evidence = recorder.summary()
            _check(digest(result) == signatures[method], f"Observer changed {method} output")
            del result
            schedule = state.summary() if state is not None else dict(pattern="FFFFF", calls=5)
            flops[method] = _counts(method, evidence, schedule, len(net.blocks))
            _write_json(
                out / f"flops_{method}.json",
                dict(**flops[method], ledger=evidence["raw_ledger"], action_hash=signatures[method]),
            )
        _exclusive()
        from atm_refresh.step_profile import profile_steps

        def prepare() -> None:
            _exclusive()
            restore()

        profile_steps(
            out,
            net,
            "forward",
            dict(vanilla="FFFFF", refresh="FFPPF"),
            signatures,
            fn,
            digest,
            lambda m: Refresh(net, "refresh") if m == "refresh" else nullcontext(),
            prepare,
        )
        summary = _summaries(rows, flops)
        _write_csv(out / "summary.csv", summary)
        _write_json(
            out / "benchmark.json",
            dict(
                model="Cosmos Policy RoboCasa 2B",
                device=torch.cuda.get_device_name(),
                torch_version=str(torch.__version__),
                cuda=str(torch.version.cuda),
                warmup=WARMUP,
                repeats=REPEATS,
                latency_scope="CUDA-synchronized host wall time for a single get_action, including adapter install and cleanup. Excludes simulator, model loading, RNG reset, validation and FLOPs hooks.",
                flops_scope="One action chunk. DiT matrix multiplications from actual projection and attention shapes, 2 FLOPs per multiply-add, plus the step-1 selector QK. Excludes preprocessing, VAE, scalar ops including softmax and extrapolation, memory transfer, indexing, sorting and padded kernel lanes.",
                observer_sha256=hashlib.sha256(Path(obs.__file__).read_bytes()).hexdigest(),
                action_hashes=signatures,
                flops=flops,
                summary=summary,
            ),
        )
    finally:
        restore()
