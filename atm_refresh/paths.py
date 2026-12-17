"""Resolve code and local assets independently, without importing either model."""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LAB = Path(os.environ.get("ATM_ROOT", REPO)).expanduser().resolve()
WAM_SOURCE = LAB / "upstream/OpenWAM"
COSMOS_SOURCE = LAB / "upstream/cosmos-policy"
GR1 = LAB / "upstream/robocasa-gr1-openwam"
CKPT = LAB / "checkpoints/openwam-official/alpha-robocasa-gr1"
WAM_WEIGHTS = "checkpoint_step_100000.safetensors"
COSMOS_CKPT = LAB / "checkpoints/cosmos-policy-robocasa"
VAE = LAB / "checkpoints/cosmos-predict2/tokenizer/tokenizer.pth"
# Preserve the interpreter's venv symlink.
COSMOS_PYTHON = LAB / ".venv-cosmos-robocasa/bin/python"
WAM_PYTHON = LAB / ".venv-openwam-official/bin/python"
SIM_PYTHON = LAB / ".venv-openwam-robocasa-gr1/bin/python"


def task_ids(model: str) -> list[str]:
    """Keep task IDs stable across workers and restarts."""
    directory = {"openwam": "wam", "cosmos": "cosmos"}[model]
    tasks = json.loads((HERE / directory / "tasks.json").read_text())
    if len(tasks) != 24 or len(set(tasks)) != 24:
        raise ValueError(f"Expected 24 distinct {model} tasks")
    return tasks


def check_paths() -> None:
    """Check local dependencies before starting any process or reserving a GPU."""
    for name in ("openwam", "cosmos"):
        task_ids(name)
    files = [
        COSMOS_PYTHON,
        WAM_PYTHON,
        SIM_PYTHON,
        REPO / "experiments/cosmos_offline.py",
        COSMOS_SOURCE / "cosmos_policy/config/config.py",
        WAM_SOURCE / "configs/deploy.yaml",
        WAM_SOURCE / "benchmarks/robocasa_gr1/policy_config.yml",
        WAM_SOURCE / "benchmarks/robocasa_gr1/single_eval.sh",
        WAM_SOURCE / "benchmarks/robocasa_gr1/single_eval.py",
        CKPT / WAM_WEIGHTS,
        CKPT / "config.yaml",
        CKPT / "normalization_stats.npy",
        VAE,
        COSMOS_CKPT / "Cosmos-Policy-RoboCasa-Predict2-2B.pt",
        COSMOS_CKPT / "robocasa_dataset_statistics.json",
        COSMOS_CKPT / "robocasa_t5_embeddings.pkl",
    ]
    missing = [p for p in files if not p.is_file()]
    for directory in (GR1, CKPT / "tokenizer"):
        if not directory.is_dir():
            missing.append(directory)
    if missing:
        raise FileNotFoundError(
            "Missing local files. See atm_refresh/README.md and ATM_ROOT.\n"
            + "\n".join(map(str, missing))
        )
