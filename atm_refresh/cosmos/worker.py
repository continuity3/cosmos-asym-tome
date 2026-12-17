"""Cosmos Policy rollout and benchmark worker, launched by atm_refresh.campaign."""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import numpy as np
import torch

from atm_refresh.paths import COSMOS_CKPT, REPO, task_ids
from atm_refresh.paths import COSMOS_SOURCE as SOURCE
from atm_refresh.paths import LAB as ROOT


def write(dest: Path, value: Any) -> None:
    """Publish JSON only after the entire measurement is serialized."""
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, dest)


def snapshot() -> tuple:
    return (
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
        random.getstate(),
        np.random.get_state(),
    )


def restore(saved: tuple) -> None:
    torch.set_rng_state(saved[0])
    torch.cuda.set_rng_state_all(saved[1])
    random.setstate(saved[2])
    np.random.set_state(saved[3])


def digest(*parts: Any) -> str:
    """Hash arrays with shape and dtype and metadata with an explicit delimiter."""
    h = hashlib.sha256()
    for x in parts:
        if isinstance(x, (int, str)):
            h.update(json.dumps(x, ensure_ascii=False).encode() + b"\0")
        else:
            a = np.ascontiguousarray(x)
            if a.dtype.hasobject or not np.isfinite(a).all():
                raise ValueError("Invalid input array")
            h.update(str((a.dtype.str, a.shape)).encode() + b"\0")
            h.update(a.tobytes())
    return h.hexdigest()


def valid_actions(result: dict) -> np.ndarray:
    a = np.asarray(result["actions"])
    if a.shape != (32, 7) or not np.isfinite(a).all():
        raise ValueError(f"Invalid action chunk {a.shape}")
    return a.copy()


class BenchDone(Exception):
    """End this worker immediately after the first real observation was benchmarked."""


class Runner:
    """The model is loaded just once. Rebuild and reseed the simulator on each side."""

    def __init__(self, out: Path, name: str, timing: bool):
        self.out, self.name, self.timing = out, name, timing
        self.ready = False
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            DETERMINISTIC="True",
            NVTE_FRAMEWORK="pytorch",
        )
        cudnn = (
            Path(sys.prefix)
            / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages/nvidia/cudnn"
        )
        if not cudnn.is_dir():
            cudnn = ROOT / ".venv-cosmos/lib/python3.10/site-packages/nvidia/cudnn"
        if cudnn.is_dir():
            os.environ.setdefault("CUDNN_PATH", str(cudnn))
        sys.path[:0] = [str(REPO / "experiments"), str(SOURCE)]
        os.chdir(SOURCE)
        # Platform constants are inferred from the invocation by this upstream release.
        if "robocasa" not in " ".join(sys.argv).lower():
            sys.argv.append("robocasa")
        import cosmos_policy.constants as c

        if (c.ROBOT_PLATFORM, c.NUM_ACTIONS_CHUNK, c.ACTION_DIM, c.PROPRIO_DIM) != (
            "ROBOCASA",
            32,
            7,
            9,
        ):
            raise RuntimeError("Wrong platform constants")
        from cosmos_policy.experiments.robot.robocasa import (
            run_robocasa_eval as official,
        )

        from atm_refresh.cosmos.cosmos_robocasa_offline import (
            forbid_uncached_text,
            local_model_loader,
        )
        from atm_refresh.cosmos.policy_refresh import Refresh

        self.adapter, self.api = Refresh, official
        self.tasks = list(official.TASK_MAX_STEPS)
        if self.tasks != task_ids("cosmos"):
            raise ValueError("Official Cosmos Policy task order changed")
        write(out / f"tasks_{name}.json", self.tasks)
        checkpoint = COSMOS_CKPT
        cfg = self.cfg = official.PolicyEvalConfig(
            config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
            ckpt_path=str(checkpoint / "Cosmos-Policy-RoboCasa-Predict2-2B.pt"),
            config_file="cosmos_policy/config/config.py",
            dataset_stats_path=str(checkpoint / "robocasa_dataset_statistics.json"),
            t5_text_embeddings_path=str(checkpoint / "robocasa_t5_embeddings.pkl"),
            task_name=self.tasks[0],
            num_trials_per_task=50,
            seed=195,
            deterministic=True,
            randomize_seed=False,
            chunk_size=32,
            num_open_loop_steps=16,
            num_denoising_steps_action=5,
            num_denoising_steps_future_state=1,
            num_denoising_steps_value=1,
            use_wrist_image=True,
            num_wrist_images=1,
            use_proprio=True,
            normalize_proprio=True,
            unnormalize_actions=True,
            trained_with_image_aug=True,
            use_variance_scale=False,
            use_jpeg_compression=True,
            flip_images=True,
            use_parallel_inference=False,
            local_log_dir=str(out / "official" / name),
            use_wandb=False,
        )
        official.set_seed_everywhere(cfg.seed)
        official.validate_config(cfg)
        forbid_uncached_text()
        official.init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
        self.stats = official.load_dataset_stats(cfg.dataset_stats_path)
        with local_model_loader(cfg.ckpt_path):
            self.model, model_cfg = official.get_model(cfg)
        assert model_cfg.dataloader_train.dataset.chunk_size == 32
        self.model.net.eval()
        torch.set_float32_matmul_precision("highest")
        self.native = official.get_action
        print("LOADED", name, len(self.model.net.blocks), flush=True)

    def preflight(self, fn: Callable[[], dict], input_hash: str) -> dict:
        """Check identity and reproducibility while rolling back every RNG stream."""
        saved = snapshot()
        hashes = {}
        net = self.model.net
        try:
            for mode in ("native", "full", "all", "refresh", "repeat"):
                restore(saved)
                if mode == "native":
                    result = valid_actions(fn())
                else:
                    with self.adapter(net, "refresh" if mode == "repeat" else mode) as adapter:
                        result = valid_actions(fn())
                    report = adapter.summary()
                    if mode == "refresh":
                        validate_refresh(report)
                        refresh = report
                    if mode == "all":
                        assert report["pattern"] == "FFPPF" and len(report["partial"]) == 2
                        assert all(r["A"] == 2156 and r["B"] == 0 for r in report["partial"])
                        all_hash = report["partition_sha256"]
                    if mode == "repeat":
                        assert report == refresh
                hashes[mode] = digest(result)
            if len({hashes[m] for m in ("native", "full", "all")}) != 1:
                raise RuntimeError(f"All-active preflight differs from vanilla {hashes}")
            assert hashes["refresh"] == hashes["repeat"] and refresh["partition_sha256"] == all_hash
        finally:
            restore(saved)
        proof = dict(
            model="cosmos",
            worker=self.name,
            pid=os.getpid(),
            input_hash=input_hash,
            action_hashes=hashes,
            all_bitwise=True,
            repeat_bitwise=True,
            tf32=torch.backends.cuda.matmul.allow_tf32,
            adapter=refresh,
        )
        write(self.out / f"ready_{self.name}.json", proof)
        print("READY", self.name, hashes, flush=True)
        self.ready = True
        return proof

    def episode(self, task: int, ep: int, method: str) -> dict:
        """Keep upstream action processing, 10 warm-up env steps and official success rules."""
        cfg, api, net = self.cfg, self.api, self.model.net
        cfg.task_name = self.tasks[task]
        api.validate_config(cfg)
        seed = cfg.seed * ep * 256
        api.set_seed_everywhere(seed)
        torch.set_float32_matmul_precision("highest")
        assert not torch.backends.cuda.matmul.allow_tf32
        env, _ = api.create_robocasa_env(cfg, seed=seed, episode_idx=ep)
        trace, chunks = [], []
        try:
            env.reset()
            state_hash = digest(env.sim.data.qpos, env.sim.data.qvel)
            desc = env.get_ep_meta()["lang"]
            assert isinstance(desc, str) and desc

            def query(*args: Any, **kwargs: Any) -> dict:
                assert args[1] is self.model and args[4] == desc
                assert kwargs["seed"] == 195 and not kwargs["randomize_seed"]
                assert kwargs["num_denoising_steps_action"] == 5
                obs = args[3]
                assert np.shape(obs["proprio"]) == (9,)
                fingerprint = digest(
                    obs["primary_image"],
                    obs["secondary_image"],
                    obs["wrist_image"],
                    obs["proprio"],
                    desc,
                    kwargs["seed"],
                )

                def fn() -> dict:
                    return self.native(*args, **kwargs)

                if self.timing:
                    from atm_refresh.cosmos import measure

                    measure.benchmark(fn, net, self.out / "bench" / "cosmos")
                    raise BenchDone
                check = None
                if not self.ready:

                    def copied() -> dict:
                        return self.native(*args[:3], copy.deepcopy(obs), *args[4:], **kwargs)

                    check = self.preflight(copied, fingerprint)
                if method == "refresh":
                    with self.adapter(net, "refresh") as st:
                        result = fn()
                    summary = st.summary()
                    validate_refresh(summary)
                else:
                    result = fn()
                    summary = None
                actions = valid_actions(result)
                action_hash = digest(actions)
                if check is not None:
                    assert (
                        check["action_hashes"]["native" if method == "vanilla" else method]
                        == action_hash
                    )
                trace.append(
                    dict(
                        input_hash=fingerprint,
                        action_hash=action_hash,
                        partition_sha256=(summary["partition_sha256"] if summary else None),
                    )
                )
                chunks.append(actions)
                return result

            with (
                patch.object(api, "get_action", query),
                open(os.devnull, "w") as null,
                contextlib.redirect_stdout(null),
            ):
                result = api.run_episode(cfg, env, desc, self.model, None, self.stats, None, ep, None)
            success, steps = bool(result[0]), int(result[1])
            assert 1 <= steps <= api.TASK_MAX_STEPS[cfg.task_name] and len(trace) == (steps + 15) // 16
            assert success or steps == api.TASK_MAX_STEPS[cfg.task_name]
            del result
            end_state = digest(env.sim.data.qpos, env.sim.data.qvel)
        finally:
            env.close()
        traj = np.stack(chunks)
        path = Path("traces") / "cosmos" / f"{task:02}" / f"{ep:02}_{method}.npz"
        file = self.out / path
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, actions=traj, steps=steps, open_loop=16)
        os.replace(tmp, file)
        return dict(
            success=success,
            steps=steps,
            calls=len(trace),
            state_hash=state_hash,
            input_hash=trace[0]["input_hash"],
            action_hash=trace[0]["action_hash"],
            final_state_hash=end_state,
            description=desc,
            seed=seed,
            noise_seed=195,
            pattern="FFPPF" if method == "refresh" else "FFFFF",
            partition_count=len(trace) if method == "refresh" else 0,
            partial_per_call=2 if method == "refresh" else 0,
            trace=trace,
            trajectory=str(path),
            trajectory_hash=digest(traj),
        )

    def pair(self, task: int, ep: int, dest: Path) -> None:
        """Publish only fully verified pairs. Retain exceptions as separate diagnostics."""
        assert 0 <= task < len(self.tasks) and 0 <= ep < 50
        methods = ("vanilla", "refresh") if (task + ep) % 2 == 0 else ("refresh", "vanilla")
        record = dict(
            model="cosmos",
            task=task,
            task_name=self.tasks[task],
            ep=ep,
            seed=195 * ep * 256,
            scene_index=ep // 10,
            max_steps=self.api.TASK_MAX_STEPS[self.tasks[task]],
            order=methods,
            worker=self.name,
        )
        for m in methods:
            record[m] = self.episode(task, ep, m)
            print("EPISODE", task, ep, m, record[m]["success"], record[m]["steps"], flush=True)
        for k in ("state_hash", "input_hash", "description", "seed", "noise_seed"):
            if record["vanilla"][k] != record["refresh"][k]:
                write(self.out / "errors" / f"{self.name}_{time.time_ns()}_unmatched.json", record)
                raise RuntimeError(f"{task}/{ep} initial {k} mismatch")
        write(dest, record)
        print("PAIR", task, ep, flush=True)


def validate_refresh(s: dict) -> None:
    assert s["calls"] == 5 and s["pattern"] == "FFPPF" and s["partition_sha256"]
    assert s["score_layers"] == s["layers"] > 0 and s["module_calls"] == 15 * s["layers"]
    assert [r["step"] for r in s["partial"]] == [2, 3]
    assert all((r["A"], r["B"], r["kv"]) == (1808, 348, 2156) for r in s["partial"])


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("name")
    cli.add_argument("--benchmark", action="store_true")
    opt = cli.parse_args()
    out, name = opt.out.resolve(), opt.name
    job = out / "jobs" / (name + ".json")
    item = None
    try:
        w = Runner(out, name, opt.benchmark)
        if opt.benchmark:
            try:
                w.episode(0, 0, "vanilla")
            except BenchDone:
                print("BENCHMARK COMPLETE", flush=True)
                return
            raise RuntimeError("benchmark callback did not run")
        while True:
            if not job.is_file():
                time.sleep(1)
                continue
            item = json.loads(job.read_text())
            if item.get("stop"):
                return
            t, e = item["task"], item["ep"]
            assert type(t) is int and type(e) is int and 0 <= t < 24 and 0 <= e < 50
            dest = out / "records" / "cosmos" / f"{t:02}" / f"{e:02}.json"
            if dest.exists():
                time.sleep(1)
                continue
            w.pair(t, e, dest)
            gc.collect()
    except Exception as exc:
        failure = dict(
            error=repr(exc), traceback=traceback.format_exc(), job=item, worker=name, pid=os.getpid()
        )
        write(out / "errors" / f"{name}_{time.time_ns()}.json", failure)
        raise


if __name__ == "__main__":
    main()
