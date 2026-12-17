"""Separate CUDA-event runs for individual joint-loop / DiT invocations."""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch


def publish(out: Path, rows: list[dict], patterns: dict[str, str]) -> None:
    """Store raw repeats and per-step statistics only after both methods are complete."""

    def export(name: str, values: list[dict]) -> None:
        target = out / name
        tmp = target.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        tmp.replace(target)

    result = []
    for method, pattern in patterns.items():
        for i, kind in enumerate(pattern):
            group = [r for r in rows if r["method"] == method and r["step"] == i]
            assert [r["rep"] for r in group] == list(range(-10, 50))
            xs = [r["ms"] for r in group if r["rep"] >= 0]
            assert all(math.isfinite(v) and v > 0 for v in xs)
            result.append(
                dict(
                    method=method,
                    step=i,
                    step_type=kind,
                    n=len(xs),
                    mean_ms=statistics.mean(xs),
                    p50_ms=statistics.median(xs),
                    p95_ms=sorted(xs)[47],
                )
            )
    export("dit_steps.csv", rows)
    export("dit_summary.csv", result)


def profile_steps(
    out: Path,
    target: Any,
    attr: str,
    patterns: dict[str, str],
    hashes: dict[str, str],
    run: Callable[[], Any],
    digest: Callable,
    adapter: Callable,
    ready: Callable,
) -> None:
    """Profile separate uncompiled forwards on the current CUDA stream. Do not alter main timing."""
    import torch

    batches = []
    steps = len(patterns["vanilla"])
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(steps)
    ]
    for beg, end in pairs:
        beg.record()
        end.record()
    for rep in range(-10, 50):
        for method in list(patterns)[:: (-1 if rep % 2 else 1)]:
            ready()
            torch.cuda.synchronize()
            count = 0
            with adapter(method):
                inner = getattr(target, attr)

                def observed(*args: Any, **kw: Any) -> Any:
                    nonlocal count
                    beg, end = pairs[count]
                    count += 1
                    beg.record()
                    value = inner(*args, **kw)
                    end.record()
                    return value

                with patch.object(target, attr, observed):
                    answer = run()
            torch.cuda.synchronize()
            assert count == steps and digest(answer) == hashes[method]
            del answer
            for i, (beg, end) in enumerate(pairs):
                batches.append(
                    dict(
                        method=method,
                        rep=rep,
                        warmup=int(rep < 0),
                        step=i,
                        step_type=patterns[method][i],
                        ms=beg.elapsed_time(end),
                    )
                )
    ready()
    publish(out, batches, patterns)
