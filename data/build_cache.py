"""
data/build_cache.py — one-pass feature extraction with on-disk caching.

Loading 1493 clips x 300 frames of silhouettes (~1.8 GB if held at once) every run is wasteful,
so we stream the dataset once and persist compact arrays to ``cache/``:

  pose_seq_norm.npy  float32 [N, 300, 17, 3]   normalized pose sequences (for the neural encoder)
  feats_<variant>.npy float32 [N, D]           handcrafted fused features per ablation variant
  ids.npy            str   [N]                 sequence id per row (not a participant id)
  labels.npy         int   [N]                 binary label (1=positive)
  meta.json                                    shapes, counts, drop log, feature names

Every dropped clip is logged and counted; the final used/total counts are written to meta.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import CACHE_ROOT, set_seed
from data.load_scoliosis1k import index_clips, iter_clips
from features.features import build_feature_names, extract_clip_features
from features.pose_features import normalize_pose_sequence

# Handcrafted feature variants materialized at cache time (used by baseline + ablations).
FEATURE_VARIANTS = {
    "legacy":        dict(pose_mode="mean_std", sil_variant="legacy", use_asym=False),  # old model
    "pose_mean":     dict(pose_mode="mean",     sil_variant="none",   use_asym=False),
    "pose_meanstd":  dict(pose_mode="mean_std", sil_variant="none",   use_asym=False),
    "pose_sil_center": dict(pose_mode="mean_std", sil_variant="legacy", use_asym=True),
    "full":          dict(pose_mode="mean_std", sil_variant="spine",  use_asym=True),   # best handcrafted
    # Task 5: fusion ablation variants
    "full_temporal": dict(pose_mode="mean_std", sil_variant="spine_temporal", use_asym=True),   # 102+4+18=124-D
    "pose_mean_sil": dict(pose_mode="mean",     sil_variant="spine_temporal", use_asym=True),   # 51+4+18=73-D
    "sil_asym":      dict(pose_mode="none",     sil_variant="spine_temporal", use_asym=True),   # 4+18=22-D
}


def build(force: bool = False) -> dict:
    set_seed()
    meta_path = CACHE_ROOT / "meta.json"
    if meta_path.exists() and not force:
        print(f"Cache already present at {CACHE_ROOT} (use force=True to rebuild).")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    records, index_stats = index_clips(verbose=True)

    pose_seqs: list[np.ndarray] = []
    feats: dict[str, list[np.ndarray]] = {k: [] for k in FEATURE_VARIANTS}
    ids: list[str] = []
    labels: list[int] = []
    classes: list[str] = []
    n_load_fail = 0

    print(f"\nExtracting features for {len(records)} clips ...")
    for i, (rec, pose, sil) in enumerate(iter_clips(records, load_sil=True, log_drops=True)):
        pose_norm = normalize_pose_sequence(pose)
        pose_seqs.append(pose_norm)
        for name, cfg in FEATURE_VARIANTS.items():
            feats[name].append(
                extract_clip_features(pose_norm, sil, pre_normalized=True, **cfg)
            )
        ids.append(rec.seq_id)
        labels.append(rec.label)
        classes.append(rec.cls)
        if (i + 1) % 200 == 0:
            print(f"  ... {i + 1} clips")

    n_used = len(ids)
    n_load_fail = index_stats["paired_clips"] - n_used

    # Persist
    np.save(CACHE_ROOT / "pose_seq_norm.npy", np.stack(pose_seqs).astype(np.float32))
    np.save(CACHE_ROOT / "ids.npy", np.array(ids))
    np.save(CACHE_ROOT / "labels.npy", np.array(labels, dtype=np.int64))
    np.save(CACHE_ROOT / "classes.npy", np.array(classes))
    feature_names = {}
    for name, cfg in FEATURE_VARIANTS.items():
        arr = np.stack(feats[name]).astype(np.float32)
        np.save(CACHE_ROOT / f"feats_{name}.npy", arr)
        feature_names[name] = build_feature_names(**cfg)

    meta = {
        "n_used": n_used,
        "index_stats": {k: v for k, v in index_stats.items() if k != "drops"},
        "dropped_missing_silhouette": index_stats["dropped_missing_silhouette"],
        "dropped_load_failure": int(n_load_fail),
        "pose_seq_shape": list(np.stack(pose_seqs).shape),
        "feature_dims": {k: int(np.stack(v).shape[1]) for k, v in feats.items()},
        "feature_names": feature_names,
        "class_counts": {c: int(classes.count(c)) for c in ("positive", "neutral", "negative")},
        "positive_clips": int(sum(labels)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nCache written to {CACHE_ROOT}")
    print(f"  used clips: {n_used}  (load failures: {n_load_fail})")
    print(f"  feature dims: {meta['feature_dims']}")
    return meta


def load_cache():
    """Return (ids, labels, classes, pose_seq_norm, feats_dict, meta). Builds if absent.

    Only loads feature variant files that actually exist on disk — new variants added to
    FEATURE_VARIANTS are populated only after a full cache rebuild (data.build_cache --force).
    """
    if not (CACHE_ROOT / "meta.json").exists():
        build()
    meta = json.loads((CACHE_ROOT / "meta.json").read_text(encoding="utf-8"))
    ids = np.load(CACHE_ROOT / "ids.npy")
    labels = np.load(CACHE_ROOT / "labels.npy")
    classes = np.load(CACHE_ROOT / "classes.npy")
    pose_seq = np.load(CACHE_ROOT / "pose_seq_norm.npy")
    feats = {}
    for k in FEATURE_VARIANTS:
        p = CACHE_ROOT / f"feats_{k}.npy"
        if p.exists():
            feats[k] = np.load(p)
    return ids, labels, classes, pose_seq, feats, meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Rebuild the cache from scratch.")
    build(force=ap.parse_args().force)
