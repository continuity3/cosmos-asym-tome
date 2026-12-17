"""Benchmark one action chunk after the rollout workers release the GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics as stats
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from atm_refresh.paths import CKPT, task_ids
from atm_refresh.paths import WAM_SOURCE as SOURCE
from atm_refresh.wam.host import load_server
from atm_refresh.wam.offline import load_input, write_csv
from atm_refresh.wam.selector import Online, install, validate_plan

METHODS = ("vanilla", "refresh")
PATTERN = {"vanilla": "FFFFFFFFFF", "refresh": "FFPPPFPPPF"}
WARM, REPEATS = 10, 50


def write_json(path: Path, obj: dict) -> None:
    """Commit a complete summary atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def digest(y: np.ndarray) -> str:
    """Hash the model's original denormalized action data without casting."""
    assert y.shape == (32, 33) and np.isfinite(y).all()
    return hashlib.sha256(y.tobytes()).hexdigest()


def alone(out: Path, label: str, wait: bool = False) -> bool:
    """Check the selected GPU, avoiding interference with other processes."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    while True:
        jobs = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        ).split()
        others = [int(p) for p in jobs if int(p) != os.getpid()]
        with (out / "gpu.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        unix=time.time(),
                        gpu=gpu,
                        label=label,
                        pid=os.getpid(),
                        jobs=list(map(int, jobs)),
                    )
                )
                + "\n"
            )
        if not others or not wait:
            return not others
        print("Waiting for exclusive GPU", others, flush=True)
        time.sleep(20)


def generate(arch: Any, kw: dict, method: str, audit: bool = False) -> np.ndarray:
    """Keep all controller state local. The timed path includes setup and teardown."""
    if method == "vanilla":
        return np.asarray(arch.generate(**kw)["actions"])
    assert method == "refresh"
    with install(arch) as state:
        result = arch.generate(**kw)
    assert "".join(state.calls) == PATTERN[method] and len(state.scores) == 30
    if audit:
        validate_plan(state.plan, state.fg)
        assert torch.isfinite(state.weight).all() and state.mask[-32:].all()
    return np.asarray(result["actions"])


def flop_model(method: str, shapes: Counter, joint: Counter) -> dict:
    """Count executed projection shapes and dense attention MACs. Treat one MAC as 2 FLOPs."""
    layers, heads, head_dim = 30, 24, 128
    width = heads * head_dim
    pattern = PATTERN[method]
    full, partial = pattern.count("F"), pattern.count("P")
    expected = Counter({(392, 392): full * layers})
    if partial:
        expected[130, 392] = partial * layers
    assert joint == expected, (joint, expected)
    # Use actual F.linear invocations in the joint loop. Native context K/V may
    # be projected on every step, while Refresh explicitly caches them once.
    linear = sum(2 * q * x * y * count for (q, x, y), count in shapes.items())
    context = sum(2 * q * x * y * count for (q, x, y), count in shapes.items() if q == 513)
    assert linear > context > 0

    # Reference arithmetic from the GR1 architecture, excluding context K/V.
    def layer(q: int, k: int) -> int:
        video = (4 * q + 2 * k) * width**2 + 2 * q * width * 14336
        action = 6 * 32 * 1024 * width + 2 * 32 * 1024 * 4096
        return 2 * (video + action)

    analytic = layers * (full * layer(360, 360) + partial * layer(98, 240))
    if analytic != linear - context:
        print(
            "Projection count differs from nominal dimensions",
            method,
            linear - context,
            analytic,
            sorted(shapes.items()),
            flush=True,
        )
    assert linear - context >= 0.95 * analytic, "incomplete projection trace"
    # A joint Q sees 392 keys. Both branches attend separately to 513 context keys.
    joint_q = sum(n * q for (q, _), n in joint.items())
    self_attention = 4 * joint_q * 392 * width
    cross_attention = 4 * joint_q * 513 * width
    matrix = linear + self_attention + cross_attention
    # Explicit FP32 score at the second FULL step only. No extra AV product.
    score = {}
    forecast = 0
    if method == "refresh":
        logits = layers * heads * 32 * 392
        score = dict(
            qk=2 * logits * head_dim,
            scale=logits,
            softmax_estimate=4 * logits,
            head_query_mean=layers * heads * 32 * 240,
            frame_sum=layers * 120,
            layer_mean=layers * 120,
        )
        # One subtract, one multiply and one add for each of three submodules.
        # Age factors are computed once per idle token per partial step.
        forecast = partial * 142 * (layers * 3072 * 3 * 3 + 1)
    extra = sum(score.values())
    return dict(
        pattern=pattern,
        matrix_TFLOPs=matrix / 1e12,
        selector_TFLOPs=extra / 1e12,
        forecast_TFLOPs=forecast / 1e12,
        total_TFLOPs=(matrix + extra + forecast) / 1e12,
        linear_FLOPs=linear,
        context_KV_FLOPs=context,
        nominal_non_context_linear_FLOPs=analytic,
        measured_non_context_linear_FLOPs=linear - context,
        context_projection_calls=sum(n for (q, _, _), n in shapes.items() if q == 513),
        self_attention_FLOPs=self_attention,
        cross_attention_FLOPs=cross_attention,
        selector_FLOPs=score,
        forecast_FLOPs=forecast,
        linear_calls=[
            dict(rows=q, in_features=x, out_features=y, count=n)
            for (q, x, y), n in sorted(shapes.items())
        ],
        joint_calls=[dict(queries=q, keys=k, count=n) for (q, k), n in sorted(joint.items())],
    )


def profile(arch: Any, kw: dict, method: str) -> tuple[np.ndarray, dict]:
    """Untimed model forward with read-only counters, removed before timed calls."""
    driver = arch.mot_driver
    assert driver.num_layers == 30 and (driver.num_heads, driver.head_dim) == (24, 128)
    shapes, joint = Counter(), Counter()
    linear = torch.nn.functional.linear
    attention = driver._mixed_attention
    state = Online(arch) if method == "refresh" else None
    loop = state.loop if state is not None else driver.run_joint_loop

    def count_linear(input: Any, weight: Any, *args: Any, **kwargs: Any) -> Any:
        rows = input.numel() // input.shape[-1]
        shapes[rows, int(weight.shape[1]), int(weight.shape[0])] += 1
        return linear(input, weight, *args, **kwargs)

    def count_attention(q_cat: Any, k_cat: Any, *args: Any, **kwargs: Any) -> Any:
        if k_cat.shape[1] == 392:
            assert q_cat.shape[0] == 1 and q_cat.shape[-1] == 3072
            joint[int(q_cat.shape[1]), int(k_cat.shape[1])] += 1
        return attention(q_cat, k_cat, *args, **kwargs)

    def count_loop(*args: Any, **kwargs: Any) -> Any:
        with patch.object(torch.nn.functional, "linear", count_linear):
            return loop(*args, **kwargs)

    with (
        patch.object(driver, "_mixed_attention", count_attention),
        patch.object(driver, "run_joint_loop", count_loop),
    ):
        y = np.asarray(arch.generate(**kw)["actions"])
    if state is not None:
        assert "".join(state.calls) == PATTERN[method] and len(state.scores) == 30
        validate_plan(state.plan, state.fg)
    return y, flop_model(method, shapes, joint)


def measure(arch: Any, kw: dict, out: Path, sha: str, hashes: dict) -> list[dict]:
    """Discard a whole campaign on process overlap, retaining affected rows separately."""
    attempt = 0
    while True:
        attempt += 1
        alone(out, f"start_{attempt}", wait=True)
        samples: list[dict] = []
        for rep in range(-WARM, REPEATS):
            for position, method in enumerate(METHODS[::-1] if rep % 2 else METHODS):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter_ns()
                y = generate(arch, kw, method)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - start) * 1e-6
                peak = torch.cuda.max_memory_allocated() / 2**20
                reserved = torch.cuda.max_memory_reserved() / 2**20
                assert digest(y) == hashes[method], (method, rep, "non-repeatable action")
                assert math.isfinite(ms) and ms > 0
                samples.append(
                    dict(
                        pair=rep,
                        warmup=int(rep < 0),
                        position=position,
                        method=method,
                        pattern=PATTERN[method],
                        ms=ms,
                        peak_mib=peak,
                        reserved_mib=reserved,
                        input_hash=sha,
                        action_hash=hashes[method],
                    )
                )
                del y
                if not alone(out, f"{attempt}:{rep}:{method}"):
                    break
            else:
                write_csv(out / "timings.csv", samples)
                if (rep + 1) % 10 == 0:
                    print("TIMING", rep + 1, flush=True)
                continue
            write_csv(out / f"overlap_{attempt}.csv", samples)
            break
        else:
            return samples


def summary(samples: list[dict], counts: dict) -> list[dict]:
    """Summarize 50 matched repeats, excluding all 10 warmups. P95 uses nearest rank."""
    assert len(samples) == 2 * (WARM + REPEATS)
    rows = []
    for method in METHODS:
        seq = [s for s in samples if s["method"] == method]
        assert [s["pair"] for s in seq] == list(range(-WARM, REPEATS))
        data = [s for s in seq if not s["warmup"]]
        assert len(data) == REPEATS and sum(s["position"] for s in data) == REPEATS // 2
        ms = [s["ms"] for s in data]
        f = counts[method]
        rows.append(
            dict(
                method=method,
                n=REPEATS,
                warmup=WARM,
                pattern=PATTERN[method],
                mean_ms=stats.mean(ms),
                median_ms=stats.median(ms),
                p95_ms=sorted(ms)[math.ceil(0.95 * REPEATS) - 1],
                peak_mib=max(s["peak_mib"] for s in data),
                reserved_mib=max(s["reserved_mib"] for s in data),
                matrix_TFLOPs=f["matrix_TFLOPs"],
                selector_TFLOPs=f["selector_TFLOPs"],
                forecast_TFLOPs=f["forecast_TFLOPs"],
                total_TFLOPs=f["total_TFLOPs"],
                speedup=1.0 if not rows else rows[0]["mean_ms"] / stats.mean(ms),
                flops_speedup=1.0 if not rows else rows[0]["total_TFLOPs"] / f["total_TFLOPs"],
            )
        )
    return rows


def run(out: Path) -> None:
    """Verify a single paired input and profile real generation on the selected GPU."""
    if not out.is_absolute():
        raise ValueError("Pass an absolute path to a fresh directory")
    out.mkdir(exist_ok=False, parents=True)
    alone(out, "before_load", wait=True)
    srv, ckpt, settings = load_server()
    arch = srv.engine.architecture
    with torch.inference_mode():
        evaluate(out, srv, arch, ckpt, settings)


def evaluate(out: Path, srv: Any, arch: Any, ckpt: str, settings: dict) -> None:
    """Check the replay against both reference predictions before measuring."""
    task = task_ids("openwam")[0]
    root = out.parents[1]
    kw, expected, sha, ref = load_input(srv, root, task)
    hashes, counts = {}, {}
    for method in METHODS:
        y = generate(arch, kw, method, audit=True)
        hashes[method] = digest(y)
        assert hashes[method] == expected[method], f"{method} action differs from the paired reference"
        traced, counts[method] = profile(arch, kw, method)
        assert digest(traced) == hashes[method], "instrumentation changed the action"
        print("PASS", method, hashes[method], counts[method]["total_TFLOPs"], flush=True)
    costs = dict(
        methods=counts,
        unit="One 32 x 33 action chunk, 10 joint denoising steps.",
        matrix="Actual linear shapes in 30 joint blocks and dense attention QK/AV. One MAC is two FLOPs.",
        selector="Extra FP32 QK on 32 by 392 scores at step 1. Softmax approximated at 4 operations per logit, plus scale and reductions.",
        forecast="Three projected submodules per idle future row. One subtract, multiply, add per channel plus age ratio.",
        exclusions="Not a full graph count. Excludes VAE, heads, text, outer projections, native softmax, norms, gates, activation, RoPE, sorting, indexing, casts, memory traffic and simulator.",
    )
    write_json(out / "flops.json", costs)
    write_json(
        out / "environment.json",
        dict(
            checkpoint=str(CKPT / ckpt),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip(),
            settings=settings,
            task=task,
            ep=0,
            generation_seed=42,
            input_hash=sha,
            hashes=hashes,
            native_reference=str(ref),
            native_checked=True,
            profiler_bitwise=True,
            refresh_checked=True,
            timing="CUDA-synchronized generate wall time, cached prompt, includes controller, cleanup and scoring, excludes RPC, file IO, simulator, IK and video decoding.",
            scripts={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob("*.py")
            },
        ),
    )
    samples = measure(arch, kw, out, sha, hashes)
    # Independent instrumentation, excluded from the end-to-end samples.
    from contextlib import nullcontext

    from atm_refresh.step_profile import profile_steps

    def prepare() -> None:
        if not alone(out, "step_profile"):
            raise RuntimeError("External compute process during step benchmark")

    def adapter(method: str) -> Any:
        return (
            patch.object(arch.mot_driver, "run_joint_loop", Online(arch).loop)
            if method == "refresh"
            else nullcontext()
        )

    profile_steps(
        out,
        arch.mot_driver,
        "run_joint_loop",
        PATTERN,
        hashes,
        lambda: np.asarray(arch.generate(**kw)["actions"]),
        digest,
        adapter,
        prepare,
    )
    report = summary(samples, counts)
    write_csv(out / "summary.csv", report)
    write_json(
        out / "complete.json",
        dict(n=REPEATS, warmup=WARM, rows=len(samples), methods=list(METHODS), input_hash=sha),
    )
    print("COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
