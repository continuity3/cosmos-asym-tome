"""Independent simulator policies with a shared, serialized OpenWAM model."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from openwam.deploy.server import PolicyServer

from atm_refresh.wam.host import fingerprint, load_server
from atm_refresh.wam.offline import save_input
from atm_refresh.wam.refresh import GR1
from atm_refresh.wam.selector import install


def save(p: Path, d: dict) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, allow_nan=False))
    tmp.replace(p)


def main(out: Path, base_port: int, lanes: int) -> None:
    srv, _, _ = load_server()
    arch = srv.engine.architecture
    arch.eval()
    assert srv.cfg.inference.inference_horizon in (None, 32)
    original = arch.generate
    pool = ThreadPoolExecutor(max_workers=1)
    active = threading.local()
    validated = set()

    @wraps(original)
    def generate(*args: Any, **kw: Any) -> dict:
        control = json.loads((out / active.lane / "control.json").read_text())
        run, method = control["run"], control["method"]
        assert method in ("vanilla", "refresh") and re.fullmatch("[a-zA-Z0-9_-]+", run)
        assert kw["seed"] == 42 and kw["action_num_frames"] == 33 and kw["num_frames"] == 9
        assert not kw["decode_video"] and kw["dit_cache"] is None and len(kw["schedule"]) == 11
        proprio = kw["proprio"]
        if torch.is_tensor(proprio):
            proprio = proprio.detach().float().cpu().numpy()
        sha = fingerprint(kw["first_frame_image"][0], proprio, kw["prompt"], kw["seed"])
        dest = out / active.lane / "live" / (run + ".jsonl")

        def invoke() -> tuple:
            if method == "vanilla":
                return original(*args, **kw), "FFFFFFFFFF", None
            with install(arch) as st:
                res = original(*args, **kw)
            assert "".join(st.calls) == "FFPPPFPPPF" and st.fg.numel() == 30
            return res, "".join(st.calls), st.fg

        start = time.perf_counter_ns()
        result, pat, mask = invoke()
        a = np.asarray(result["actions"])
        ms = (time.perf_counter_ns() - start) * 1e-6
        assert a.shape == (32, 33) and np.isfinite(a).all()
        if run.startswith("t00_s000_vanilla_") and not dest.exists():
            save_input(out / "inputs/openwam.npz", kw, proprio, sha)
        if method not in validated:
            again, _, _ = invoke()
            assert np.array_equal(a, again["actions"])
            if method == "vanilla":
                check = GR1(arch, "control", True)
                with patch.object(arch.mot_driver, "run_joint_loop", check.loop):
                    y = original(*args, **kw)
                assert np.array_equal(y["actions"], a)
            validated.add(method)
            save(
                out / ("first_" + method + ".json"),
                dict(
                    pid=os.getpid(),
                    input_hash=sha,
                    method=method,
                    action_hash=hashlib.sha256(a.tobytes()).hexdigest(),
                    pattern=pat,
                    equal=True,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                ),
            )
        record = dict(
            method=method,
            steps=pat,
            ms=ms,
            seed=42,
            input_hash=sha,
            action_hash=hashlib.sha256(a.tobytes()).hexdigest(),
            mask=mask.tolist() if mask is not None else [],
        )
        with dest.open("a") as f:
            f.write(json.dumps(record) + "\n")
        return result

    arch.generate = generate

    def serve(i: int) -> None:
        """The model queue serializes reset and predict. Action buffers belong to one client only."""
        try:
            s = PolicyServer(srv.engine, srv.cfg)

            def dispatch(f: Any, *args: Any) -> Any:
                active.lane = "w" + str(i)
                return f(*args)

            pool.submit(dispatch, s._init_policy).result()
            fn, reset = s.predict, s.reset
            s.predict = lambda obs: pool.submit(dispatch, fn, obs).result()
            s.reset = lambda: pool.submit(dispatch, reset).result()
            s.run(host="127.0.0.1", port=base_port + i)
        except BaseException:
            traceback.print_exc()
            os._exit(7)

    for i in range(lanes):
        threading.Thread(target=serve, args=(i,), daemon=True).start()
    for _ in range(120):
        try:
            for i in range(lanes):
                with socket.create_connection(("127.0.0.1", base_port + i), timeout=2):
                    pass
            break
        except OSError:
            time.sleep(1)
    else:
        raise RuntimeError("Listener startup timeout")
    save(
        out / "listening.json",
        dict(pid=os.getpid(), port=base_port, lanes=lanes, torch=torch.__version__),
    )
    print("READY", os.getpid(), base_port, lanes, flush=True)
    while True:
        time.sleep(10)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
