"""Run paired ATM-Refresh rollouts and a serial GPU benchmark on RoboCasa."""

from __future__ import annotations

import argparse
import collections
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from atm_refresh.paths import (
    COSMOS_PYTHON,
    HERE,
    LAB,
    REPO,
    WAM_PYTHON,
    WAM_SOURCE,
    check_paths,
    task_ids,
)
from atm_refresh.report import validate

BASE = 19172
MODELS = ("cosmos", "openwam")


def save(p: Path, obj: Any) -> None:
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, p)


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def event(*args: Any) -> None:
    print(time.strftime("%m-%d %H:%M:%S"), *args, flush=True)


def machine() -> tuple:
    free, util = map(
        int,
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            timeout=12,
        )
        .strip()
        .split(","),
    )
    procs = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ],
        text=True,
        timeout=12,
    )
    used = {int(r.split(",")[0]): int(r.split(",")[1]) for r in procs.splitlines() if r.strip()}
    host = (
        int(
            next(
                s.split()[1]
                for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith("MemAvailable:")
            )
        )
        // 1024
    )
    return free, util, used, host


def env(wam: bool) -> dict:
    ex = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    ex.pop("PYTHONOPTIMIZE", None)
    ex["PYTHONPATH"] = os.pathsep.join(map(str, (REPO, WAM_SOURCE) if wam else (REPO,)))
    if wam:
        ex.update(OMP_NUM_THREADS="4")
    return ex


def model(name: str) -> str:
    return "cosmos" if name.startswith("c") else "openwam"


class Campaign:
    """One GPU reservation for both models, one isolated simulator per active lane."""

    def __init__(
        self,
        root: Path,
        lock: Any,
        *,
        smoke: bool = False,
        wam_workers: int = 5,
        cosmos_workers: int = 5,
    ) -> None:
        self.smoke = smoke
        self.limit = 1 if smoke else 1200
        self.names = {m: task_ids(m) for m in MODELS}
        self.root = root
        self.lock = lock
        self.proc = {}
        self.since = {}
        self.jobs = {}
        self.done = {m: set() for m in MODELS}
        self.defects = collections.Counter()
        self.attempts = collections.Counter()
        self.pause = {}
        self.retire = set()
        self.stop = False
        self.next_spawn = 0.0
        self.last_report = 0.0
        self.last_save = 0.0
        self.stats = (0, 0, {}, 0)
        self.wam_limit = 1 if smoke else wam_workers
        self.cosmos_limit = 1 if smoke else cosmos_workers
        self.capacity = 9800
        self.low_ram = 0
        self.cooldown = 0.0
        self.turn = 0
        for sub in ("jobs", "logs", "records", "errors", "bench", "inputs"):
            (root / sub).mkdir(exist_ok=True)
        for m in MODELS:
            for f in (root / "records" / m).glob("*/*.json"):
                self.accept(m, int(f.parent.name), int(f.stem))
            event("resume", m, len(self.done[m]))
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(self, "stop", True))

    def accept(self, m: str, t: int, e: int) -> None:
        if self.smoke and (t, e) != (0, 0):
            raise ValueError("Use a separate directory for smoke tests")
        validate(self.path(m, t, e), self.root, self.names)
        self.done[m].add((t, e))

    def path(self, m: str, t: int, e: int) -> Path:
        return self.root / "records" / m / f"{t:02}" / f"{e:02}.json"

    def next(self, m: str) -> tuple | None:
        busy = {v for k, v in self.jobs.items() if model(k) == m}
        # Round robin over tasks and five scenes; every task receives each id 0..49.
        order = [r + 10 * j for r in range(10) for j in range(5)] if m == "cosmos" else range(50)
        candidates = [
            (t, e)
            for e in order
            for t in range(24)
            if (t, e) not in self.done[m] and (t, e) not in busy and self.defects[m, t, e] < 3
        ]
        if self.smoke:
            return (0, 0) if (0, 0) in candidates else None
        for pair in candidates:
            if all(pair[0] != other[0] for other in busy):
                return pair
        return candidates[0] if candidates else None

    def assign(self, name: str) -> bool:
        pair = self.next(model(name))
        if pair is None:
            return False
        self.jobs[name] = pair
        self.since[name] = time.time()
        save(self.root / "jobs" / (name + ".json"), dict(task=pair[0], ep=pair[1]))
        event("ASSIGN", name, *pair)
        return True

    def start(self, name: str, cmd: list, wam: bool = False) -> None:
        target = self.root / "logs" / f"{name}.log"
        with target.open("ab") as log:
            log.write(f"\n{time.time()} {cmd}\n".encode())
            p = subprocess.Popen(
                list(map(str, cmd)),
                cwd=WAM_SOURCE if wam else LAB,
                env=env(wam),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(self.lock.fileno(),),
            )
        self.proc[name] = p
        self.since[name] = time.time()
        self.next_spawn = time.time() + 9
        event("START", name, p.pid)

    def terminate(self, name: str) -> None:
        p = self.proc.get(name)
        if p and p.poll() is None:
            event("release own process group", name, p.pid)
            try:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=10)
            except ProcessLookupError:
                pass

    def foreign(self) -> set:
        own = {p.pid for p in self.proc.values()}
        result = set()
        for pid in self.stats[2]:
            try:
                if pid not in own and os.getsid(pid) not in own:
                    result.add(pid)
            except ProcessLookupError:
                pass
        return result

    def status(self, phase: str, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_save < 6:
            return
        self.last_save = now
        free, util, used, host = self.stats
        data = dict(
            phase=phase,
            pid=os.getpid(),
            updated_unix=now,
            gpu_free_mib=free,
            gpu_utilization=util,
            gpu_processes_mib=used,
            host_free_mib=host,
            counts={m: len(self.done[m]) for m in MODELS},
            target_pairs=self.limit * len(MODELS),
            smoke=self.smoke,
            models=MODELS,
            workers={
                n: dict(pid=p.pid, job=self.jobs.get(n), elapsed=round(now - self.since[n]))
                for n, p in self.proc.items()
            },
            retry_counts={str(k): v for k, v in self.defects.items()},
            waiting_external=list(self.foreign()),
        )
        save(self.root / "status.json", data)
        with (self.root / "gpu.jsonl").open("a") as f:
            f.write(
                json.dumps({k: v for k, v in data.items() if k not in ("retry_counts", "workers")})
                + "\n"
            )
        report = HERE / "report.py"
        if report.exists() and (force or now - self.last_report > 45):
            self.last_report = now
            try:
                with (self.root / "logs" / "report.log").open("ab") as f:
                    subprocess.run(
                        [sys.executable, "-B", str(report), str(self.root)],
                        stdout=f,
                        stderr=f,
                        timeout=90,
                        check=True,
                    )
            except Exception as exc:
                event("REPORT ERROR", exc)

    def pool_ready(self) -> bool:
        f = self.root / "listening.json"
        return "server" in self.proc and f.exists() and load(f)["pid"] == self.proc["server"].pid

    def warm(self, name: str) -> bool:
        f = self.root / f"ready_{name}.json"
        return f.exists() and name in self.proc and load(f)["pid"] == self.proc[name].pid

    def first_wam(self) -> bool:
        if "server" not in self.proc:
            return False
        return all(
            (self.root / f"first_{m}.json").exists()
            and load(self.root / f"first_{m}.json")["pid"] == self.proc["server"].pid
            for m in ["vanilla", "refresh"]
        )

    def manage(self) -> None:
        now = time.time()
        for name, p in list(self.proc.items()):
            if name in self.jobs:
                t, e = self.jobs[name]
                m = model(name)
                if self.path(m, t, e).exists():
                    self.accept(m, t, e)
                    del self.jobs[name]
                    self.attempts[name] = 0
                    event("PAIR", name, t, e, len(self.done[m]))
                    if name not in self.retire and not self.stop and self.assign(name):
                        continue
                    save(self.root / "jobs" / (name + ".json"), dict(stop=True))
            if (
                name == "server"
                and not any(k.startswith("w") for k in self.proc)
                and self.next("openwam") is None
            ):
                self.retire.add("server")
                self.terminate(name)
            if name == "server" and not self.pool_ready() and now - self.since[name] > 560:
                self.terminate(name)
            if name in self.jobs and now - self.since[name] > 1600:
                self.terminate(name)
            if p.poll() is None:
                continue
            event("EXIT", name, p.returncode)
            del self.proc[name]
            if name in self.jobs:
                t, e = self.jobs.pop(name)
                self.defects[model(name), t, e] += 1
                with (self.root / "errors" / "attempts.jsonl").open("a") as h:
                    h.write(
                        json.dumps(dict(name=name, task=t, ep=e, code=p.returncode, time=now)) + "\n"
                    )
                self.attempts[name] += 1
                self.pause[name] = now + min(1200, 20 * 2 ** min(6, self.attempts[name] - 1))
            if name == "server" and name not in self.retire:
                for n in list(self.proc):
                    if n.startswith("w"):
                        self.terminate(n)
                self.pause[name] = now + 30
            self.retire.discard(name)
        if self.stop or now < self.next_spawn or self.foreign():
            return
        if (self.root / "hold").exists():
            return
        free, _, used, host = self.stats
        cosmos_workers = [n for n in self.proc if n.startswith("c")]
        wam_workers = [n for n in self.proc if n.startswith("w")]
        self.low_ram = self.low_ram + 1 if host < 4200 or free < 2400 else 0
        if self.low_ram >= 3 and not self.retire and (len(cosmos_workers) > 1 or len(wam_workers) > 1):
            # Release one reservation when its current pair completes. Avoid
            # oscillating on temporary simulator creation and model load peaks.
            victim = max(cosmos_workers) if len(cosmos_workers) > 1 else max(wam_workers)
            self.retire.add(victim)
            self.cooldown = now + 600
            self.low_ram = 0
            event("DRAIN", victim, host, free)
        if host < 4500 or free < 2600 or now < self.cooldown:
            return
        wam_pending = self.next("openwam") is not None
        cosmos_pending = self.next("cosmos") is not None
        if wam_pending and "server" not in self.proc:
            if self.pause.get("server", 0) <= now and free > 30500 and host > 27000:
                self.start(
                    "server",
                    [WAM_PYTHON, "-u", HERE / "wam/pool.py", self.root, BASE, self.wam_limit],
                    True,
                )
            return
        if wam_pending and not self.pool_ready():
            return
        if wam_pending and not wam_workers:
            if self.pause.get("w0", 0) <= now and self.assign("w0"):
                self.start("w0", [sys.executable, "-u", HERE / "wam/client.py", self.root, "w0", BASE])
            return
        if wam_pending and not self.first_wam():
            return
        if any(not self.warm(n) for n in cosmos_workers):
            return
        demand = max([self.capacity] + [used.get(self.proc[n].pid, 0) + 3750 for n in cosmos_workers])

        def spawn_cosmos() -> bool:
            if (
                not cosmos_pending
                or free < demand
                or host < 13500
                or (self.root / "hold_cosmos").exists()
            ):
                return False
            for i in range(self.cosmos_limit):
                n = "c" + str(i)
                if n not in self.proc and now >= self.pause.get(n, 0) and self.assign(n):
                    self.start(n, [COSMOS_PYTHON, "-u", HERE / "cosmos/worker.py", self.root, n])
                    return True
            return False

        if len(cosmos_workers) < 1 and spawn_cosmos():
            return
        if wam_pending and free > 3600 and host > 8700 and len(wam_workers) < self.wam_limit:
            if len(wam_workers) >= 3 and len(cosmos_workers) < 3 and spawn_cosmos():
                return
            for i in range(self.wam_limit):
                n = "w" + str(i)
                if n not in self.proc and now >= self.pause.get(n, 0) and self.assign(n):
                    self.start(n, [sys.executable, "-u", HERE / "wam/client.py", self.root, n, BASE + i])
                    return
        spawn_cosmos()

    def measure(self) -> bool:
        failed = []
        for m, mark in (("openwam", "complete.json"), ("cosmos", "benchmark.json")):
            dest = self.root / "bench" / m
            tries = 0
            while not (dest / mark).exists() and not self.stop:
                self.stats = machine()
                if self.stats[2] or self.stats[0] < 32000:
                    self.status("waiting_exclusive")
                    time.sleep(15)
                    continue
                if dest.exists():
                    dest.rename(self.root / "bench" / f"{m}_attempt_{time.time_ns()}")
                cmd = (
                    [WAM_PYTHON, "-u", HERE / "wam/benchmark.py", dest]
                    if m == "openwam"
                    else [
                        COSMOS_PYTHON,
                        "-u",
                        HERE / "cosmos/worker.py",
                        self.root,
                        "final",
                        "--benchmark",
                    ]
                )
                self.start("bench", cmd, m == "openwam")
                while self.proc["bench"].poll() is None:
                    self.stats = machine()
                    self.status("measuring_" + m)
                    if self.stop:
                        self.terminate("bench")
                    time.sleep(4)
                rc = self.proc.pop("bench").returncode
                event("TIMING END", m, rc)
                if not (dest / mark).exists():
                    tries += 1
                    if tries >= 3:
                        event("REVIEW BENCHMARK", m)
                        failed.append(m)
                        break
                    time.sleep(30)
        return not failed

    def run(self) -> None:
        try:
            while not self.stop:
                try:
                    self.stats = machine()
                except Exception as exc:
                    event("GPU CHECK", exc)
                    time.sleep(15)
                    continue
                self.manage()
                self.status("accuracy" if not self.foreign() else "external_gpu")
                if not self.proc and all(len(self.done[m]) == self.limit for m in MODELS):
                    if self.smoke:
                        self.status("smoke_complete", True)
                        return
                    ok = self.measure()
                    if not self.stop:
                        self.status("complete" if ok else "review_benchmark", True)
                    if not ok:
                        raise RuntimeError("Inspect benchmark logs")
                    return
                if not self.proc and all(self.next(m) is None for m in MODELS):
                    self.status("review_failed_pairs", True)
                    raise RuntimeError("Inspect failed pairs in errors/")
                time.sleep(2)
        finally:
            for n in list(self.proc):
                self.terminate(n)
            if self.stop:
                self.status("stopped", True)


def main() -> None:
    if not __debug__:
        raise RuntimeError("Evidence checks require Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", help="New or resumable output directory")
    parser.add_argument("--check", action="store_true", help="Check local paths only")
    parser.add_argument("--smoke", action="store_true", help="One pair per model, without timing")
    parser.add_argument("--wam-observation", type=Path, help="Optional original GR1 observation folder")
    parser.add_argument("--wam-reference", type=Path, help="Matching OpenWAM benchmark environment.json")
    for name in ("wam", "cosmos"):
        parser.add_argument(f"--{name}-workers", type=int, default=5, choices=range(1, 6))
    opt = parser.parse_args()
    if not opt.check and opt.out is None:
        parser.error("provide an output directory")
    if bool(opt.wam_observation) != bool(opt.wam_reference):
        parser.error("pass both --wam-observation and --wam-reference")
    if opt.wam_observation:
        if opt.smoke:
            parser.error("smoke tests skip timing")
        for path in [
            opt.wam_reference,
            *(
                opt.wam_observation / name
                for name in ("metadata.json", "arrays.npz", "conditioning.png")
            ),
        ]:
            if not path.is_file():
                parser.error(f"missing {path}")
    check_paths()
    if opt.check:
        print("Local paths and both task lists verified")
        return
    out = opt.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a+") as lock, (LAB / ".gpu.lock").open("a+") as gpu:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = out / "protocol.json"
        protocol = dict(smoke=opt.smoke, version=1, tasks={m: task_ids(m) for m in MODELS})
        if opt.wam_observation:
            protocol["openwam_replay"] = dict(
                observation=str(opt.wam_observation.resolve()),
                reference=str(opt.wam_reference.resolve()),
            )
        if marker.exists():
            if load(marker) != protocol:
                raise ValueError("Protocol mismatch. Use a separate output directory")
        elif any(p.name != "campaign.lock" for p in out.iterdir()):
            raise ValueError("Unrecognized output directory. Choose a new path")
        else:
            save(marker, protocol)
        event("WAIT FOR GPU LOCK")
        fcntl.flock(gpu, fcntl.LOCK_EX)
        Campaign(
            out, gpu, smoke=opt.smoke, wam_workers=opt.wam_workers, cosmos_workers=opt.cosmos_workers
        ).run()


if __name__ == "__main__":
    main()
