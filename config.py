"""
config.py — Central configuration for the Adaptive Spine Posture pipeline (Scoliosis1K, Path A).

Everything here is derived from ``__file__`` so the project is portable: there are NO
hard-coded absolute paths (the old loader contained ``C:\\aishahsofea\\...`` and
``C:\\Users\\...`` — those are gone). Seeds, the resolved device, and the results root all
live here so that every experiment reads the same values.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------
# Paths (all relative to the project root)
# ----------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
POSE_ROOT = DATASET_ROOT / "Scoliosis1K-pose-pkl"
SIL_ROOT = DATASET_ROOT / "Scoliosis1K-sil-pkl"
PARTITION_FILE = PROJECT_ROOT / "data" / "Scoliosis1K_118.json"  # official 1:1:8 split (vendored)

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = PROJECT_ROOT / "cache"
FIG_ROOT = PROJECT_ROOT / "figures"
TABLE_ROOT = PROJECT_ROOT / "tables"

for _d in (RESULTS_ROOT, CACHE_ROOT):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------
# Dataset constants (official Table 1 — DO NOT fabricate)
# ----------------------------------------------------------------------------------------
CLASSES = ("positive", "neutral", "negative")
NUM_KEYPOINTS = 17          # ViTPose / MS-COCO
POSE_CHANNELS = 3           # (x_pixel, y_pixel, confidence)
SIL_SIZE = 64               # silhouettes are 64x64
SEQ_LEN = 300               # every clip is exactly 300 frames (verified)

# MS-COCO 17-keypoint ordering (ViTPose, as released in Scoliosis1K-Pose)
COCO_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
KP = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

# ----------------------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------------------
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed python / numpy / torch (if present) for deterministic runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Determinism without crippling cuDNN performance on the tiny models we use.
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_device() -> str:
    """Resolve compute device. CUDA is used when available; CPU is the fallback."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ----------------------------------------------------------------------------------------
# Run config + persistence
# ----------------------------------------------------------------------------------------
@dataclass
class RunConfig:
    """Resolved configuration persisted with every experiment."""

    run_name: str
    seed: int = DEFAULT_SEED
    device: str = field(default_factory=get_device)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    extra: dict = field(default_factory=dict)

    def save(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def results_dir(run_name: str) -> Path:
    d = RESULTS_ROOT / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d
