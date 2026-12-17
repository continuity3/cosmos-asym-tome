"""Evaluate recorded GR1 observations in a single live model process."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from openwam.deploy.denoise_schedule import make_schedule
from PIL import Image

from atm_refresh.wam.host import fingerprint


def save_input(file: Path, kw: dict, proprio: Any, sha: str) -> None:
    """Save the first vanilla observation locally, outside of timing, without pickle."""
    image = np.asarray(kw["first_frame_image"][0], dtype=np.uint8)
    if not isinstance(kw["prompt"], str):
        raise TypeError("Expected a single text prompt")
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        image=image,
        proprio=np.asarray(proprio, dtype=np.float32),
        prompt=kw["prompt"],
        sha=sha,
    )
    tmp.replace(file)


def load_input(srv: Any, root: Path, task: str) -> tuple:
    """Check either the local closed-loop sample or an explicitly pinned legacy capture."""
    arch = srv.engine.architecture
    replay = json.loads((root / "protocol.json").read_text()).get("openwam_replay")
    if replay:
        ref = Path(replay["observation"])
        meta = json.loads((ref / "metadata.json").read_text())
        env = json.loads(Path(replay["reference"]).read_text())
        assert meta["job"]["task"] == env["task"] == task and meta["job"]["env_seed"] == env["ep"] == 0
        assert (
            meta["generation_seed"],
            meta["height"],
            meta["width"],
            meta["cfg_scale"],
            meta["num_inference_steps"],
        ) == (42, 384, 320, 1, 10)
        with np.load(ref / "arrays.npz", allow_pickle=False) as data:
            proprio = data["proprio_normalized"]
        image = Image.open(ref / "conditioning.png").convert("RGB")
        prompt = meta["prompt"]
        sha = env["input_hash"]
        expected = env["hashes"]
    else:
        ref = root / "inputs/openwam.npz"
        pair = json.loads((root / "records/openwam/00/00.json").read_text())
        assert pair["task_name"] == task and pair["ep"] == 0
        with np.load(ref, allow_pickle=False) as data:
            image = Image.fromarray(data["image"]).convert("RGB")
            prompt = str(data["prompt"])
            proprio, sha = data["proprio"], str(data["sha"])
        expected = {method: pair[method]["action_hash"] for method in ("vanilla", "refresh")}
        assert pair["vanilla"]["input_hash"] == pair["refresh"]["input_hash"] == sha
    if proprio.size != 80 or sha != fingerprint(image, proprio, prompt, 42):
        raise ValueError("Saved observation fingerprint mismatch")
    shift = arch.action_backbone.shift_action
    schedule = make_schedule(
        "sync",
        video_scheduler=arch.video_scheduler,
        action_scheduler=arch.action_scheduler,
        num_steps=10,
        shift=shift,
        shift_video=arch.video_backbone.shift_video,
    )
    assert len(schedule) == 11
    kw = dict(
        schedule=schedule,
        prompt=prompt,
        first_frame_image=[image],
        proprio=torch.as_tensor(proprio, device="cuda"),
        num_frames=9,
        action_num_frames=33,
        height=384,
        width=320,
        seed=42,
        tiled=True,
        num_inference_steps=10,
        shift=shift,
        dit_cache=None,
        decode_video=False,
        profile=False,
        cfg_scale=1.0,
        cfg_merge=False,
        vace_cache=srv.engine._vace_cache,
        prompt_embed_cache=srv.engine._prompt_embed_cache,
    )
    return kw, expected, sha, ref


def write_csv(file: Path, rows: list) -> None:
    """Persist incremental, complete rows."""
    tmp = file.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)
