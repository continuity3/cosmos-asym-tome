"""OpenWAM client lane. Use a fresh official simulator for each side of each pair."""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

from atm_refresh.paths import task_ids
from atm_refresh.wam.rollout import parse, run_episode, telemetry, write


def main(out: Path, lane: str, port: int) -> None:
    tasks = task_ids("openwam")
    assert len(tasks) == len(set(tasks)) == 24
    write(out / ("tasks_" + lane + ".json"), tasks)
    d = out / lane
    for f in ("live", "episodes", "logs"):
        (d / f).mkdir(parents=True, exist_ok=True)
    job = out / "jobs" / (lane + ".json")
    while True:
        if not job.exists():
            time.sleep(1)
            continue
        item = json.loads(job.read_text())
        if item.get("stop"):
            return
        t, e = item["task"], item["ep"]
        assert 0 <= t < 24 and 0 <= e < 50
        record = out / "records" / "openwam" / f"{t:02}" / f"{e:02}.json"
        if record.exists():
            time.sleep(1)
            continue
        record.parent.mkdir(parents=True, exist_ok=True)
        pair = dict(model="openwam", task=t, task_name=tasks[t], ep=e, seed=e, lane=lane)
        for method in ["vanilla", "refresh"] if (e + t) % 2 == 0 else ["refresh", "vanilla"]:
            key = f"t{t:02}_s{e:03}_{method}"
            file = d / "episodes" / (key + ".json")
            if file.exists():
                r = json.loads(file.read_text())
                assert r["task"] == tasks[t] and r["method"] == method and r["seed"] == e
            else:
                run = key + "_" + uuid.uuid4().hex[:12]
                log = d / "logs" / (run + ".log")
                print("START", lane, run, flush=True)
                run_episode(d, tasks[t], e, method, 720, run, port, log)
                info = parse(log.read_text(errors="replace"), e, 720)
                trace = d / "live" / (run + ".jsonl")
                details = telemetry(trace, method, info["steps"])
                for line in trace.read_text().splitlines():
                    x = json.loads(line)
                    assert x["steps"] == ("FFPPPFPPPF" if method == "refresh" else "FFFFFFFFFF")
                    assert len(set(x["mask"])) == (30 if method == "refresh" else 0)
                r = dict(
                    task=tasks[t],
                    method=method,
                    seed=e,
                    run=run,
                    calls=details["replans"],
                    **info,
                    **details,
                )
                write(file, r)
            pair[method] = r
            print("DONE", key, r["success"], r["steps"], flush=True)
        for k in ("state_hash", "input_hash"):
            assert pair["vanilla"][k] == pair["refresh"][k], (k, t, e)
        write(record, pair)
        print("MATCH", t, e, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
