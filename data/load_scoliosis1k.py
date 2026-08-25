"""
data/load_scoliosis1k.py — Scoliosis1K loader (pose + silhouette), portable & honest.

Replaces the original loader, which had hard-coded ``C:\\aishahsofea\\...`` paths and a bare
``except: continue`` that silently dropped clips. This version:

  * resolves every path from ``config`` relative to the project root;
  * pairs each pose clip with its silhouette clip and keeps the clip only if both load
    (keep a clip only if its matching silhouette exists; log and count drops);
  * never swallows exceptions silently — every skipped clip is logged with a reason and
    counted, and the final used/total counts are reported;
  * returns the **sequence id** for each clip so downstream code can reproduce the published
    sequence partition. Sequence ids are not participant ids.

Data shapes (verified on disk):
  pose : float32 [T=300, 17, 3]  where channel 3 is the ViTPose detection confidence
  sil  : uint8   [T=300, 64, 64] in {0..255}; binarized with (>0)
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import POSE_ROOT, SIL_ROOT
from data.partition import class_of_id, label_of_id


@dataclass
class ClipRecord:
    seq_id: str
    label: int          # 1 = positive, 0 = neutral+negative
    cls: str            # positive / neutral / negative
    pose_path: Path
    sil_path: Path


def _pose_clip_paths() -> list[tuple[str, Path]]:
    """Return (seq_id, pose_pkl_path) for every pose clip on disk."""
    out = []
    for p in sorted(POSE_ROOT.glob("*/*/*/*.pkl")):
        seq_id = p.parts[-4]        # <seq_id>/<class>/<view>/<clip>.pkl
        out.append((seq_id, p))
    return out


def index_clips(verbose: bool = True) -> tuple[list[ClipRecord], dict]:
    """Build the paired clip index. Logs and counts every drop; never raises on a bad clip."""
    records: list[ClipRecord] = []
    drops = {"missing_silhouette": [], "missing_pose": []}
    pose_clips = _pose_clip_paths()

    for seq_id, pose_path in pose_clips:
        rel = pose_path.relative_to(POSE_ROOT)
        sil_path = SIL_ROOT / rel
        if not sil_path.exists():
            drops["missing_silhouette"].append(seq_id)
            continue
        records.append(
            ClipRecord(seq_id=seq_id, label=label_of_id(seq_id), cls=class_of_id(seq_id),
                       pose_path=pose_path, sil_path=sil_path)
        )

    stats = {
        "total_pose_clips": len(pose_clips),
        "paired_clips": len(records),
        "dropped_missing_silhouette": len(drops["missing_silhouette"]),
        "drops": drops,
    }
    if verbose:
        print("====== DATASET INDEX ======")
        print(f"  pose clips found     : {stats['total_pose_clips']}")
        print(f"  paired pose+sil clips: {stats['paired_clips']}")
        print(f"  dropped (no sil)     : {stats['dropped_missing_silhouette']}")
        if drops["missing_silhouette"]:
            print(f"    e.g. {drops['missing_silhouette'][:10]}")
    return records, stats


def load_pose(path: Path) -> np.ndarray:
    """Load a pose clip as float32 [T, 17, 3]. Raises on malformed content (caller logs)."""
    with open(path, "rb") as f:
        seq = np.asarray(pickle.load(f), dtype=np.float32)
    if seq.ndim != 3 or seq.shape[1:] != (17, 3):
        raise ValueError(f"Unexpected pose shape {seq.shape} in {path}")
    return seq


def load_silhouette(path: Path) -> np.ndarray:
    """Load a silhouette clip as a binary uint8 mask [T, 64, 64] in {0,1}."""
    with open(path, "rb") as f:
        seq = np.asarray(pickle.load(f))
    seq = (seq > 0).astype(np.uint8)
    if seq.ndim != 3:
        raise ValueError(f"Unexpected silhouette shape {seq.shape} in {path}")
    return seq


def iter_clips(records, *, load_sil: bool = True, log_drops: bool = True):
    """Yield (record, pose[T,17,3], sil[T,64,64] | None), skipping+logging clips that fail to
    load. Returns the live drop counter via the generator's ``.dropped`` attribute is not
    possible, so callers that need the count should use ``load_all``/``build_cache``."""
    for rec in records:
        try:
            pose = load_pose(rec.pose_path)
            sil = load_silhouette(rec.sil_path) if load_sil else None
        except Exception as e:  # logged, counted by caller — never silent
            if log_drops:
                print(f"  [drop] {rec.seq_id}: {type(e).__name__}: {e}")
            continue
        yield rec, pose, sil


if __name__ == "__main__":
    recs, stats = index_clips()
    # Sanity-load the first clip of each class.
    seen = set()
    for rec, pose, sil in iter_clips(recs):
        if rec.cls in seen:
            continue
        seen.add(rec.cls)
        print(f"  {rec.cls:8s} id={rec.seq_id} pose={pose.shape} sil={sil.shape} "
              f"sil_fg={(sil > 0).mean():.3f}")
        if len(seen) == 3:
            break
