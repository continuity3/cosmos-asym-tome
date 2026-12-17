"""Shared OpenWAM runtime settings and fingerprints for deployed and offline generation."""

import hashlib
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from openwam.deploy.server import build_server_from_config

from atm_refresh.paths import CKPT, WAM_WEIGHTS
from atm_refresh.paths import WAM_SOURCE as SOURCE


def fingerprint(image, proprio, prompt, seed) -> str:
    """Hash actual image and model-space proprio along with text and noise seed."""
    h = hashlib.sha256()
    h.update(np.asarray(image, dtype=np.uint8).tobytes())
    h.update(np.asarray(proprio, dtype=np.float32).tobytes())
    h.update(str((prompt, int(seed))).encode())
    return h.hexdigest()


def load_server() -> tuple[Any, str, dict]:
    """Disable competing caches and compilation in both benchmark and simulator."""
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    cfg = OmegaConf.load(SOURCE / "configs/deploy.yaml")
    settings = {
        "optimization.dit_cache.enabled": False,
        "optimization.compile.enabled": False,
        "optimization.prompt_embed_cache.maxsize": 160,
        "inference.denoise_steps": 10,
        "inference.denoise_mode": "sync",
        "optimization.decode_video": False,
    }
    for key, value in settings.items():
        OmegaConf.update(cfg, key, value, merge=False)
    ckpt = WAM_WEIGHTS
    srv = build_server_from_config(cfg, str(CKPT), device="cuda", ckpt_name=ckpt)
    arch = srv.engine.architecture
    arch.eval()
    return srv, ckpt, settings
