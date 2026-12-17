"""Offline paired RoboCasa report. Run python3 -B report.py /absolute/run_root."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any

TASKS, EPISODES = 24, 50
PER_MODEL = TASKS * EPISODES
MODELS = {"openwam": "OpenWAM · GR1", "cosmos": "Cosmos Policy · 2B"}
LANES = {"openwam": "w0", "cosmos": "c0"}
PHASES = {
    "smoke_complete": "两组冒烟测试完成",
    "accuracy": "闭环评测",
    "external_gpu": "检测到外部 GPU 作业",
    "waiting_exclusive": "等待 GPU 独占",
    "measuring_openwam": "OpenWAM 独占测速",
    "measuring_cosmos": "Cosmos 独占测速",
    "review_benchmark": "测速待复核",
    "review_failed_pairs": "等待复核失败记录",
    "stopped": "已停止",
    "complete": "已完成",
}
METHODS = {"vanilla": "Vanilla", "refresh": "ATM-Refresh"}
SCENES = {
    "openwam": "GR1 · 每任务种子 0–49 · 最多 720 步 · 每 32 步重规划 · 生成种子 42 · FFPPPFPPPF",
    "cosmos": "每任务 5 组场景 × 10 局 · 环境种子 195 × 局号 × 256 · 执行 16 步再规划 · 噪声种子 195 · FFPPF",
}
PAIR_FIELDS = [
    "model",
    "task",
    "task_name",
    "ep",
    "seed",
    "state_hash",
    "input_hash",
    *[m + "_" + k for m in METHODS for k in ("success", "steps", "calls")],
]
MEASUREMENTS = ("mean_ms", "median_ms", "p95_ms", "peak_mib", "tflops", "speedup", "flops_speedup")
Row = dict[str, Any]


def atomic(dest: Path, text: str) -> None:
    """Publish a complete file in one rename, including when another reader is watching."""
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def write_csv(dest: Path, rows: list[Row], fields: list[str] | None = None) -> None:
    """Retain empty numeric cells for undefined rates."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(dest, stream.getvalue())


def load(src: Path) -> Any:
    """Read a worker's committed JSON."""
    return json.loads(src.read_text(encoding="utf-8"))


def check(condition: bool, msg: str) -> None:
    """Reject invalid evidence even under python -O."""
    if not condition:
        raise ValueError(msg)


def task_names(root: Path, model: str) -> list[str]:
    """A worker publishes the task order before beginning its first rollout."""
    file = root / f"tasks_{LANES[model]}.json"
    if not file.exists():
        return [""] * TASKS
    names = load(file)
    check(
        isinstance(names, list)
        and len(names) == TASKS
        and all(isinstance(n, str) and n.strip() for n in names)
        and len(set(names)) == TASKS,
        f"Invalid task list {file}",
    )
    return names


def validate(src: Path, root: Path, names: dict[str, list[str]]) -> Row:
    """Check model, ID, seed, per-method fields and both initial SHA-256 fingerprints."""
    data = load(src)
    check(isinstance(data, dict), "expected pair object")
    model, task, ep, seed = (data[k] for k in ("model", "task", "ep", "seed"))
    check(
        model in MODELS
        and type(task) is int
        and type(ep) is int
        and 0 <= task < TASKS
        and 0 <= ep < EPISODES,
        "invalid model, task or episode",
    )
    check(src == root / "records" / model / f"{task:02}" / f"{ep:02}.json", "path/ID mismatch")
    check(type(seed) is int and seed == (ep if model == "openwam" else 195 * ep * 256), "seed mismatch")
    name = data["task_name"]
    check(
        isinstance(name, str)
        and bool(name.strip())
        and (name == names[model][task] if names[model][task] else name not in names[model]),
        "task name mismatch",
    )
    row = {field: data[field] for field in PAIR_FIELDS[:5]}
    for m in METHODS:
        side = data[m]
        check(isinstance(side, dict) and type(side["success"]) is bool, f"{m} invalid result")
        check(
            side.get("seed", seed) == seed
            and side.get("task", name) == name
            and side.get("method", m) == m,
            f"{m} wrong seed, task or method",
        )
        for k in ("steps", "calls"):
            check(type(side[k]) is int and side[k] > 0, f"{m} invalid {k}")
        check(side["calls"] <= side["steps"], f"{m} more calls than steps")
        for k in ("success", "steps", "calls"):
            row[f"{m}_{k}"] = int(side[k])
    a, b = data["vanilla"], data["refresh"]
    for key in ("state_hash", "input_hash"):
        check(
            isinstance(a[key], str)
            and re.fullmatch("[0-9a-f]{64}", a[key]) is not None
            and a[key] == b[key],
            f"invalid or mismatched {key}",
        )
        row[key] = a[key]
    for key in ("noise_seed", "generation_seed", "description"):
        check(a.get(key) == b.get(key), f"mismatched {key}")
    names[model][task] = name
    return row


def metrics(rows: list[Row], target: int) -> Row:
    """Pool matched episodes within one model. No unobserved failures are imputed."""
    n = len(rows)
    v = sum(x["vanilla_success"] for x in rows)
    r = sum(x["refresh_success"] for x in rows)
    both = sum(x["refresh_success"] * x["vanilla_success"] for x in rows)
    return dict(
        n=n,
        target=target,
        vanilla_success=v if n else None,
        refresh_success=r if n else None,
        vanilla_pct=100 * v / n if n else None,
        refresh_pct=100 * r / n if n else None,
        delta_pp=100 * (r - v) / n if n else None,
        both=both if n else None,
        only_vanilla=v - both if n else None,
        only_refresh=r - both if n else None,
        neither=n - v - r + both if n else None,
    )


def benchmark(root: Path, model: str) -> dict[str, Row]:
    """Read only committed 10+50 exclusive runs. Ignore all worker timings."""
    folder = root / "bench" / model
    wam = model == "openwam"
    marker = folder / ("complete.json" if wam else "benchmark.json")
    if not marker.exists():
        return {}
    meta = load(marker)
    check(meta["warmup"] == 10 and meta["n" if wam else "repeats"] == 50, "unexpected repeat count")
    result = {}
    with (folder / "summary.csv").open(newline="", encoding="utf-8") as f:
        for item in csv.DictReader(f):
            m = item["method"]
            check(m in METHODS and m not in result and int(item["n"]) == 50, "wrong method or count")
            item["tflops"] = item["total_TFLOPs" if wam else "matmul_tflops"]
            result[m] = {k: float(item[k]) for k in MEASUREMENTS}
            check(all(math.isfinite(x) and x > 0 for x in result[m].values()), "invalid benchmark")
    check(result.keys() == METHODS.keys(), "incomplete methods")
    for item in result.values():
        for key, ratio in (("mean_ms", "speedup"), ("tflops", "flops_speedup")):
            check(
                math.isclose(result["vanilla"][key] / item[key], item[ratio], rel_tol=1e-4),
                f"inconsistent {ratio}",
            )
    return result


def stamp(epoch: float | None = None) -> str:
    """Format server-independent snapshot times in China Standard Time."""
    tz = timezone(timedelta(hours=8))
    value = datetime.now(tz) if epoch is None else datetime.fromtimestamp(epoch, tz)
    return value.strftime("%Y-%m-%d %H:%M:%S")


def rate(row: Row, method: str) -> str:
    """Display numerator and observed paired denominator with a zero-origin bar."""
    if not row["n"]:
        return "—"
    pct = row[method + "_pct"]
    return (
        f"<strong>{pct:.1f}%</strong> <small>{row[method + '_success']}/{row['n']}</small>"
        f'<div class="rail"><i class="{method}" style="width:{pct:.4f}%"></i></div>'
    )


def delta(row: Row) -> str:
    """Express differences in percentage points, without implying significance."""
    d = row["delta_pp"]
    if d is None:
        return "—"
    cls = "up" if d > 0 else "down" if d < 0 else ""
    return f'<strong class="{cls}">{d:+.2f}</strong>'


def timings(model: str, bench: dict[str, Row]) -> str:
    """Format independently measured action-chunk timings with their FLOP scopes."""
    if not bench:
        return '<p class="pending">独占测速与 FLOPs 待完成。并行评测的耗时不用于计算加速比。</p>'
    scope = "矩阵运算、分区评分和外推估算" if model == "openwam" else "矩阵运算，含动作评分的 QK"
    html = (
        f"<h3>独占 GPU · 单次动作块推理</h3><p>每种方法预热 10 次，正式 50 次。"
        f"计算量为{scope}，不含仿真。倍数相对本模型 Vanilla。</p>"
        '<div class="scroll"><table><thead><tr><th>方法</th><th>均值 ms</th><th>P50 ms</th>'
        "<th>P95 ms</th><th>峰值 MiB</th><th>TFLOPs / 块</th><th>实测加速</th>"
        "<th>计算量比</th></tr></thead><tbody>"
    )
    for k, label in METHODS.items():
        b = bench[k]
        html += (
            f"<tr><td>{label}</td><td>{b['mean_ms']:.2f}</td><td>{b['median_ms']:.2f}</td>"
            f"<td>{b['p95_ms']:.2f}</td><td>{b['peak_mib']:.0f}</td><td>{b['tflops']:.3f}</td>"
            f"<td>{b['speedup']:.3f}×</td><td>{b['flops_speedup']:.3f}×</td></tr>"
        )
    return html + "</tbody></table></div>"


CSS = """
*{box-sizing:border-box}body{margin:0;background:#f2f6f8;color:#193144;font:15px/1.55 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{max-width:1170px;margin:auto;padding:30px 20px 64px}
header,section,article{border-radius:18px;padding:24px;background:white;box-shadow:0 3px 14px #13384c09}
header{background:#123248;color:#fff;padding:28px 32px}header p,header small{color:#d6e4e8}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(23px,4vw,34px)}h2{font-size:21px}h3{margin-top:16px}
p,small,.dim{color:#576e7b}small{font-size:13px}header .rail{height:9px;background:#38586b}
.rail{height:5px;border-radius:6px;margin-top:6px;background:#ebf1f4;overflow:hidden}
i{display:block;height:100%;background:#58d3b8}.vanilla{background:#5273c3}.refresh{background:#00947a}
.cards,.dual{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}
.dual strong{font-size:25px;display:block}.dual>div{padding:12px;background:#f7fafb;border-radius:10px}
.dual small{display:block}.up{color:#02765f}.down{color:#b54734}.tag{color:#92f1dc;letter-spacing:2px}
section{margin:18px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{white-space:nowrap;text-align:right;padding:10px 11px;border-bottom:1px solid #e3ebed}
th{background:#edf4f6;color:#506879;font-weight:600}td:first-child,th:first-child{text-align:left}
td:first-child{white-space:normal;min-width:175px;overflow-wrap:anywhere}tbody tr:hover{background:#f3faf9}
.pending{padding:12px 14px;background:#f0f5f7;border-radius:8px;margin-top:14px}
.warn{background:#ffebe2;color:#913b21;padding:14px;border-radius:10px;overflow-wrap:anywhere}
a{color:#005e7a;text-decoration:none}summary{cursor:pointer;font-weight:600;margin:15px 0}
@media(max-width:760px){.cards{grid-template-columns:1fr}main{padding:12px}header,article,section{padding:16px}}
"""


def render(report: Row, tasks: list[Row]) -> str:
    """Build a standalone, no-network snapshot. Escape every worker-controlled label."""
    n, total = report["pairs"], report["target"]
    status = report["status"]
    details = []
    if status.get("phase"):
        phase = str(status["phase"])
        details.append(escape(PHASES.get(phase, phase)))
    if isinstance(status.get("updated_unix"), (float, int)):
        details.append("队列更新 " + stamp(status["updated_unix"]))
    if isinstance(status.get("gpu_free_mib"), (float, int)):
        details.append(f"可用显存 {status['gpu_free_mib']:,.0f} MiB")
    if isinstance(status.get("gpu_utilization"), (float, int)):
        details.append(f"GPU 利用率 {status['gpu_utilization']:.0f}%")
    jobs = {model: [] for model in MODELS}
    if isinstance(status.get("workers"), dict):
        for lane, worker in sorted(status["workers"].items()):
            job = worker.get("job") if isinstance(worker, dict) else None
            if isinstance(job, list) and len(job) == 2 and all(type(x) is int for x in job):
                for model, first_lane in LANES.items():
                    if re.fullmatch(first_lane[0] + r"\d+", lane):
                        jobs[model].append(f"任务 {job[0]:02} · 局 {job[1]:02}")
        details.append(f"已分配 {sum(map(len, jobs.values()))} 对")
    smoke = report.get("smoke", False)
    scope = (
        "冒烟测试 · 每个模型只跑首个任务一对，不计入正式结果，不测速"
        if smoke
        else "每个模型 24 项任务，每项 50 对"
    )
    task_total = 1 if smoke else TASKS
    title = "配对完成" if n == total else "配对进度"
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboCasa · 配对评测</title><style>{CSS}</style><main><header>
<div class="tag">ROBOCASA / {title}</div><h1>动作关注 ATM-Refresh 闭环成功率</h1>
<p>Vanilla 与 ATM-Refresh · {scope}</p>
<b>{n:,} / {total:,} 对 · {100 * n / total:.2f}%</b>　已核验 {2 * n:,} / {2 * total:,} 局
<div class="rail"><i style="width:{100 * n / total:.4f}%"></i></div>
<p>快照 {report["created_cst"]}（北京时间）</p><small>{"　·　".join(details)}</small></header>"""
    if report["errors"]:
        html += (
            '<details open class="warn"><summary>数据核验异常 · 相关记录或测速已排除</summary>'
            + "<br>".join(map(escape, report["errors"]))
            + "</details>"
        )
    html += '<div class="cards">'
    for model, row in report["models"].items():
        html += f"""<article><h2><a href="#{model}">{MODELS[model]} ↘</a></h2>
        <p>{row["n"]:,} / {row["target"]:,} 对 · {row["complete_tasks"]} / {task_total} 个任务跑满</p>
        <div class="dual">"""
        for key, label in METHODS.items():
            html += f"<div>{label}<br>{rate(row, key)}</div>"
        html += f"</div>成功率差 {delta(row)} 个百分点"
        if row["n"]:
            html += (
                f"<p>仅 Refresh 成功 {row['only_refresh']}　仅 Vanilla 成功 {row['only_vanilla']}"
                f"<br>均成功 {row['both']}　均失败 {row['neither']}</p>"
            )
        if jobs[model]:
            html += f"<p>已分配 {len(jobs[model])} 对<br><small>{'　/　'.join(jobs[model])}</small></p>"
        html += "</article>"
    html += """</div><p>同一模型内按已配对局数汇总。两侧的初始状态与首个策略输入哈希必须相同。
    未完成局不入分母，空白项用 — 表示。进度不均时，阶段结果受任务构成影响。两模型的任务和环境不同，分别解读。</p>"""
    for model, name in MODELS.items():
        html += f"""<section id="{model}"><h2>{name}</h2><p>{SCENES[model]}</p>
        {"" if smoke else timings(model, report["benchmarks"][model])}
        <h3>分任务结果</h3><p>差值为 ATM-Refresh 减 Vanilla，单位为百分点。仅 R、仅 V 是分别只有一方成功的配对数。</p>
        <div class="scroll"><table><thead><tr><th>任务</th><th>已配对</th><th>Vanilla</th>
        <th>ATM-Refresh</th><th>差值</th><th>仅 R</th><th>仅 V</th><th>均成功</th><th>均失败</th>
        </tr></thead><tbody>"""
        for t in tasks:
            if t["model"] != model:
                continue
            label = escape(t["task_name"] or "等待任务清单")
            counts = "".join(
                f"<td>{t[k] if t['n'] else '—'}</td>"
                for k in ("only_refresh", "only_vanilla", "both", "neither")
            )
            html += (
                f"<tr><td><small>{t['task']:02}</small>　{label}</td><td>{t['n']}/{t['target']}</td>"
                f"<td>{rate(t, 'vanilla')}</td><td>{rate(t, 'refresh')}</td>"
                f"<td>{delta(t)}</td>{counts}</tr>"
            )
        html += "</tbody></table></div></section>"
    return (
        html
        + "<p>F 表示完整计算，P 表示部分刷新。静态快照，重新生成后刷新页面查看最新结果。</p></main></html>"
    )


def run(root: Path) -> Row:
    """Validate and export a snapshot. Failed evidence is visible and never counted."""
    check(root.is_dir(), f"Missing run directory {root}")
    out = root / "reports"
    out.mkdir(exist_ok=True)
    smoke = (root / "protocol.json").is_file() and load(root / "protocol.json").get("smoke", False)
    names, errors, rows = {}, [], []
    for model in MODELS:
        try:
            names[model] = task_names(root, model)
        except (OSError, ValueError) as exc:
            errors.append(f"{model}: {exc}")
    for src in sorted((root / "records").glob("**/*.json")):
        if src.name.startswith("."):
            continue
        try:
            row = validate(src, root, names)
            check(not smoke or (row["task"], row["ep"]) == (0, 0), "unexpected record in smoke test")
            rows.append(row)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{src.relative_to(root)}: {exc}")
    tasks, models, benches = [], {}, {}
    episodes = 1 if smoke else EPISODES
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        for t in range(1 if smoke else TASKS):
            tasks.append(
                dict(
                    model=model,
                    task=t,
                    task_name=names[model][t] if model in names else "",
                    **metrics([x for x in group if x["task"] == t], episodes),
                )
            )
        models[model] = dict(
            model=model,
            **metrics(group, 1 if smoke else PER_MODEL),
            complete_tasks=sum(x["n"] == episodes for x in tasks if x["model"] == model),
        )
        try:
            benches[model] = benchmark(root, model) if len(rows) == PER_MODEL * len(MODELS) else {}
        except (KeyError, OSError, TypeError, ValueError, csv.Error) as exc:
            errors.append(f"bench/{model}: {exc}")
            benches[model] = {}
        for method in METHODS:
            for field in MEASUREMENTS:
                models[model][method + "_" + field] = benches[model].get(method, {}).get(field)
    status = {}
    if (root / "status.json").exists():
        try:
            raw = load(root / "status.json")
            check(isinstance(raw, dict), "expected object")
            fields = ("phase", "updated_unix", "gpu_free_mib", "gpu_utilization", "workers")
            status = {k: raw[k] for k in fields if k in raw}
        except (OSError, ValueError) as exc:
            errors.append(f"status.json: {exc}")
    report = dict(
        created_cst=stamp(),
        pairs=len(rows),
        target=(1 if smoke else PER_MODEL) * len(MODELS),
        smoke=smoke,
        models=models,
        benchmarks=benches,
        status=status,
        errors=errors,
    )
    html = render(report, tasks)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    write_csv(out / "paired.csv", rows, PAIR_FIELDS)
    write_csv(out / "by_task.csv", tasks)
    write_csv(out / "summary.csv", list(models.values()))
    atomic(out / "progress.html", html)
    atomic(out / "summary.json", payload + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = run(parser.parse_args().root.resolve())
    print(f"{result['pairs']}/{result['target']} pairs, {len(result['errors'])} errors")
    if result["errors"]:
        raise SystemExit("\n".join(result["errors"][:10]))
