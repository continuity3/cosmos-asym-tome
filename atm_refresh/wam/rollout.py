"""Seeded simulator wrapper and validation for the official GR1 client."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from atm_refresh.paths import GR1, SIM_PYTHON
from atm_refresh.paths import REPO as CODE_ROOT
from atm_refresh.paths import WAM_SOURCE as REPO

OFFICIAL = REPO / "benchmarks/robocasa_gr1"
HORIZON = 32
RESULT = re.compile(
    r"^\[RESULT\] episode=0 success=(True|False) step=(\d+) reward=(\S+) terminated=(True|False) truncated=(True|False)\s*$",
    re.M,
)
TIMEOUT = re.compile(r"^\[RESULT\] episode=0 failed max_steps=(\d+)\s*$", re.M)
HASH = re.compile("[0-9a-f]{64}")


def write(path: Path, data: dict) -> None:
    """Atomically publish control or result JSON."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def seeded_client() -> int:
    """Run official client with an explicit constructor seed, in this child only."""
    import numpy as np

    seed = int(os.environ["PAIR_SEED"])
    random.seed(seed)
    np.random.seed(seed)
    sys.path[0] = str(OFFICIAL)
    import gymnasium as gym
    import single_eval

    make = gym.make

    def seeded_make(env_id: str, **kwargs):
        if env_id != os.environ["PAIR_TASK"]:
            raise ValueError(f"Unexpected task {env_id}")
        # RoboCasa reset() seeds NumPy's global RNG, but robosuite also uses
        # a Generator created once by the constructor with a separate seed.
        env = make(env_id, seed=seed, **kwargs)
        base = env.unwrapped.env
        if base.seed != seed:
            raise RuntimeError("Constructor seed did not reach robosuite")
        original_reset = env.reset

        def reset(*args, **kw):
            if kw.get("seed") != seed:
                raise RuntimeError("Unexpected reset seed")
            result = original_reset(*args, **kw)
            state = hashlib.sha256()
            for value in (base.sim.data.qpos, base.sim.data.qvel):
                arr = np.ascontiguousarray(value)
                state.update(str((arr.dtype, arr.shape)).encode())
                state.update(arr.tobytes())
            print(f"[PAIR] seed={seed} state={state.hexdigest()}", flush=True)
            return result

        env.reset = reset
        return env

    gym.make = seeded_make
    # Count every failed IK step. The stock client logs just the first and
    # every 50th failure. Actions and the simulator's success rule are unchanged.
    policy = single_eval.OpenWAMRoboCasaGR1Policy
    original_close = policy.close

    def close(self) -> None:
        print(f"[PAIR] steps={self._step} ik_failures={self._ik_failures}", flush=True)
        original_close(self)

    policy.close = close
    return single_eval.main(sys.argv[3:])


def parse(log: str, seed: int, limit: int) -> dict:
    """Check both official result lines and the simulator trace."""
    finals = RESULT.findall(log)
    timed = TIMEOUT.findall(log)
    states = re.findall(r"^\[PAIR\] seed=(\d+) state=([a-f0-9]{64})$", log, re.M)
    counts = re.findall(r"^\[PAIR\] steps=(\d+) ik_failures=(\d+)$", log, re.M)
    rates = re.findall(r"^Success rate: ([01])/1 => ", log, re.M)
    if len(states) != 1 or int(states[0][0]) != seed or len(counts) != 1 or len(rates) != 1:
        raise RuntimeError("Missing reset, IK or success trace")
    # Official client prints a second 'failed max_steps' marker even when
    # an unsuccessful episode terminated early. Prefer the real step count.
    if len(finals) > 1 or len(timed) > 1 or (timed and int(timed[0]) != limit):
        raise RuntimeError("Conflicting episode markers")
    if finals:
        ok, n, reward, terminated, truncated = finals[0]
        success, steps = ok == "True", int(n)
        if not math.isfinite(float(reward)):
            raise RuntimeError("Nonfinite reward")
    elif timed:
        success, steps, terminated, truncated = False, limit, "False", "False"
    else:
        raise RuntimeError("No terminal result")
    actual, failures = map(int, counts[0])
    if (
        int(rates[0]) != int(success)
        or not 1 <= steps == actual <= limit
        or not 0 <= failures <= steps
        or (timed and success)
    ):
        raise RuntimeError("Simulator trace does not match terminal result")
    return dict(
        success=success,
        steps=steps,
        terminated=terminated == "True",
        truncated=truncated == "True",
        state_hash=states[0][1],
        ik_failures=failures,
        ik_warnings=log.count("WARNING: IK not converged"),
    )


def telemetry(path: Path, method: str, steps: int) -> dict:
    """Require one completed synchronous generation for each started horizon."""
    expected = (steps + HORIZON - 1) // HORIZON
    end = time.monotonic() + 10
    while True:
        raw = path.read_bytes() if path.exists() else b""
        if raw.endswith(b"\n") and raw.count(b"\n") >= expected:
            break
        if time.monotonic() > end:
            raise RuntimeError(f"Incomplete server trace, expected {expected} rows in {path}")
        time.sleep(0.1)
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != expected:
        raise RuntimeError(f"Wrong replan count in {path}, got {len(rows)} expected {expected}")
    for row in rows:
        if (
            row["method"] != method
            or row["seed"] != 42
            or not all(HASH.fullmatch(row[k]) for k in ("input_hash", "action_hash"))
            or not 0 < float(row["ms"]) < math.inf
        ):
            raise RuntimeError(f"Invalid server trace in {path}")
    return dict(
        input_hash=rows[0]["input_hash"],
        action_hash=rows[0]["action_hash"],
        generation_seed=rows[0]["seed"],
        replans=len(rows),
        horizon=HORIZON,
        mean_ms=sum(float(r["ms"]) for r in rows) / len(rows),
        trace_sha256=hashlib.sha256(raw).hexdigest(),
    )


def run_episode(
    out: Path, task: str, seed: int, method: str, limit: int, run: str, port: int, log: Path
) -> None:
    """Launch one fresh official simulator process via the stock shell wrapper."""
    config = (OFFICIAL / "policy_config.yml").read_text()
    for key, val in (("num_episodes", 1), ("seed", seed), ("max_steps", limit)):
        config, n = re.subn(rf"(?m)^{key}:.*$", f"{key}: {val}", config)
        if n != 1:
            raise RuntimeError(f"Unexpected policy template field {key}")
    with tempfile.TemporaryDirectory(dir=log.parent) as tmp:
        cfg = Path(tmp) / "policy.yml"
        cfg.write_text(config)
        runner = Path(tmp) / "seeded-client"
        runner.write_text('#!/bin/sh\nexec "$PAIR_PYTHON" "$PAIR_DRIVER" --seeded-client "$@"\n')
        runner.chmod(0o700)
        env = dict(
            os.environ,
            PYTHONHASHSEED="0",
            PYTHONDONTWRITEBYTECODE="1",
            PAIR_SEED=str(seed),
            PAIR_TASK=task,
            PAIR_DRIVER=str(Path(__file__).resolve()),
            PAIR_PYTHON=str(SIM_PYTHON),
            PYTHONPATH=os.pathsep.join((str(REPO), str(CODE_ROOT))),
            ROBOCASA_GR1_PATH=str(GR1),
            ROBOCASA_GR1_PYTHON=str(runner),
            POLICY_CONFIG_PATH=str(cfg),
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            MUJOCO_EGL_DEVICE_ID="0",
        )
        control = dict(method=method, run=run)
        write(out / "control.json", control)
        with log.open("xb") as stream:
            status = subprocess.run(
                ["bash", str(OFFICIAL / "single_eval.sh"), task, str(port), "127.0.0.1"],
                env=env,
                cwd=REPO,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if status.returncode or json.loads((out / "control.json").read_text()) != control:
            raise RuntimeError(f"Client exit {status.returncode} or control changed. See {log}")


if __name__ == "__main__":
    if sys.argv[1:2] != ["--seeded-client"]:
        raise SystemExit("Use python -m atm_refresh.campaign from the repository root")
    raise SystemExit(seeded_client())
