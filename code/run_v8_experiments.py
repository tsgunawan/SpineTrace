"""Reproducible v8 audit experiments for the SpineTrace revision.

This script deliberately uses the published Scoliosis1K_118 *sequence* partition.  The local
release has no sequence-to-participant map, so neither the split nor the confidence intervals
are described as participant grouped.  All model selection is confined to TRAIN_SET; TEST_SET
is scored once per fitted experiment.  The primary endpoint is three-class classification.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from numba import njit, prange
from scipy.signal import savgol_filter
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import KP  # noqa: E402
from data.build_cache import load_cache  # noqa: E402
from data.partition import load_official_partition, partition_summary  # noqa: E402

OUT = ROOT / "results"
CFG = ROOT / "configs"
OUT.mkdir(parents=True, exist_ok=True)
CFG.mkdir(parents=True, exist_ok=True)

SEED = 20260825
CLASS_ORDER = np.array(["negative", "neutral", "positive"])
CLASS_TO_INT = {c: i for i, c in enumerate(CLASS_ORDER)}
PAIR_NAMES = [
    ("eyes", KP["left_eye"], KP["right_eye"]),
    ("ears", KP["left_ear"], KP["right_ear"]),
    ("shoulders", KP["left_shoulder"], KP["right_shoulder"]),
    ("elbows", KP["left_elbow"], KP["right_elbow"]),
    ("wrists", KP["left_wrist"], KP["right_wrist"]),
    ("hips", KP["left_hip"], KP["right_hip"]),
    ("knees", KP["left_knee"], KP["right_knee"]),
    ("ankles", KP["left_ankle"], KP["right_ankle"]),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clinical_v5(pose: np.ndarray) -> np.ndarray:
    """Reimplement v5 Eq. (16) on the temporally averaged normalized skeleton."""
    mu = pose.mean(axis=1)
    sl, sr = mu[:, KP["left_shoulder"], :2], mu[:, KP["right_shoulder"], :2]
    hl, hr = mu[:, KP["left_hip"], :2], mu[:, KP["right_hip"], :2]
    sm, hm = (sl + sr) / 2.0, (hl + hr) / 2.0
    length = np.maximum(np.linalg.norm(sm - hm, axis=1), 1e-6)
    return np.column_stack(
        [
            np.abs(sl[:, 1] - sr[:, 1]) / length,
            np.abs(hl[:, 1] - hr[:, 1]) / length,
            (sm[:, 0] - hm[:, 0]) / length,
            (sm[:, 0] - hm[:, 0]) / (sm[:, 1] - hm[:, 1] + 1e-6),
            (sr[:, 1] - sl[:, 1]) / length,
        ]
    ).astype(np.float32)


def pav_features(pose: np.ndarray) -> np.ndarray:
    """PAV from Zhou et al. (2025): 8 bilateral pairs x 3 deviations, IQR filtered.

    The three per-frame elements are absolute vertical deviation, bilateral-midpoint deviation
    from the hip-centre midline, and absolute bilateral angle. Min-max scaling is intentionally
    left to the training-fold Pipeline.
    """
    hip_mid_x = (pose[:, :, KP["left_hip"], 0] + pose[:, :, KP["right_hip"], 0]) / 2.0
    raw = []
    for _, left, right in PAIR_NAMES:
        xl, yl = pose[:, :, left, 0], pose[:, :, left, 1]
        xr, yr = pose[:, :, right, 0], pose[:, :, right, 1]
        raw.extend(
            [
                np.abs(yl - yr),
                np.abs((xl + xr) / 2.0 - hip_mid_x),
                np.abs(np.arctan2(yl - yr, xl - xr)),
            ]
        )
    values = np.stack(raw, axis=2)  # N,T,24
    q1 = np.quantile(values, 0.25, axis=1, keepdims=True)
    q3 = np.quantile(values, 0.75, axis=1, keepdims=True)
    iqr = q3 - q1
    keep = (values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)
    sums = np.where(keep, values, 0.0).sum(axis=1)
    counts = keep.sum(axis=1)
    return (sums / np.maximum(counts, 1)).astype(np.float32)


def pose_stats(pose: np.ndarray) -> np.ndarray:
    return np.concatenate([pose.mean(axis=1).reshape(len(pose), -1), pose.std(axis=1).reshape(len(pose), -1)], axis=1).astype(np.float32)


def assemble_features(pose: np.ndarray, cached: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    p102 = pose_stats(pose)
    clin = clinical_v5(pose)
    sil3 = cached["legacy"][:, 102:105].astype(np.float32)
    pav = pav_features(pose)
    names_pose = [f"mean_{j}_{c}" for j in range(17) for c in ("x", "y", "confidence")] + [
        f"sd_{j}_{c}" for j in range(17) for c in ("x", "y", "confidence")
    ]
    clin_names = ["shoulder_height_abs", "hip_tilt_abs", "trunk_shift_signed", "spine_inclination", "shoulder_elevation_signed"]
    pav_names = [f"pav_{pair}_{measure}" for pair, _, _ in PAIR_NAMES for measure in ("vertical", "midline", "angle")]
    features = {
        "pose_mean_51": p102[:, :51],
        "pose_mean_sd_102": p102,
        "silhouette_3": sil3,
        "clinical_5": clin,
        "pose_silhouette_105": np.concatenate([p102, sil3], axis=1),
        "spinetrace_110": np.concatenate([p102, sil3, clin], axis=1),
        "pav_24": pav,
    }
    names = {
        "pose_mean_51": names_pose[:51],
        "pose_mean_sd_102": names_pose,
        "silhouette_3": ["sil_area", "sil_center_asymmetry", "sil_vertical_balance"],
        "clinical_5": clin_names,
        "pose_silhouette_105": names_pose + ["sil_area", "sil_center_asymmetry", "sil_vertical_balance"],
        "spinetrace_110": names_pose + ["sil_area", "sil_center_asymmetry", "sil_vertical_balance"] + clin_names,
        "pav_24": pav_names,
    }
    return features, names


def model_spec(name: str, n_classes: int):
    if name == "rbf_svm":
        return Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced"))]), {
            "clf__C": [0.01, 0.1, 1, 10, 100, 1000],
            "clf__gamma": ["scale", 1e-4, 1e-3, 1e-2, 1e-1],
        }
    if name == "logistic":
        return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED))]), {"clf__C": [0.01, 0.1, 1, 10, 100]}
    if name == "linear_svm":
        return Pipeline([("scale", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", dual="auto", random_state=SEED, max_iter=10000))]), {"clf__C": [0.01, 0.1, 1, 10, 100]}
    if name == "random_forest":
        return Pipeline([("clf", RandomForestClassifier(class_weight="balanced", n_estimators=500, random_state=SEED, n_jobs=-1))]), {"clf__max_depth": [None, 8, 16], "clf__min_samples_leaf": [1, 3, 8], "clf__max_features": ["sqrt", 0.5]}
    if name == "hist_gradient_boosting":
        return Pipeline([("clf", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED, early_stopping=True))]), {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [15, 31], "clf__l2_regularization": [0.0, 1.0]}
    raise ValueError(name)


def decision_scores(estimator, x: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x))
    return np.asarray(estimator.predict_proba(x))


def choose_threshold(y: np.ndarray, scores: np.ndarray, mode: str) -> tuple[float, float]:
    candidates = np.unique(scores)
    best_f1 = max(candidates, key=lambda t: f1_score(y, scores >= t, zero_division=0))
    eligible = [t for t in candidates if recall_score(y, scores >= t, zero_division=0) >= 0.90]
    sens90 = max(eligible) if eligible else float(np.min(candidates))
    return float(best_f1), float(sens90)


def metric_record(y: np.ndarray, pred: np.ndarray, scores: np.ndarray, n_classes: int) -> dict:
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(n_classes))).tolist(),
    }
    p, r, f, support = precision_recall_fscore_support(y, pred, labels=list(range(n_classes)), zero_division=0)
    for i in range(n_classes):
        out[f"class_{i}_precision"] = float(p[i])
        out[f"class_{i}_recall"] = float(r[i])
        out[f"class_{i}_f1"] = float(f[i])
        out[f"class_{i}_support"] = int(support[i])
    try:
        if n_classes == 2:
            out["roc_auc"] = float(roc_auc_score(y, scores))
        else:
            # Decision values are converted to a monotonic row-wise softmax solely for the
            # multiclass one-vs-rest AUC calculation; they are not reported as probabilities.
            z = scores - scores.max(axis=1, keepdims=True)
            soft = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            out["macro_ovr_auc"] = float(roc_auc_score(y, soft, multi_class="ovr", average="macro"))
    except ValueError:
        pass
    return out


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, scores: np.ndarray, n_classes: int, reps: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    rows = []
    by_class = [np.where(y == c)[0] for c in range(n_classes)]
    for _ in range(reps):
        idx = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_class])
        m = metric_record(y[idx], pred[idx], scores[idx], n_classes)
        rows.append({k: v for k, v in m.items() if isinstance(v, float)})
    keys = sorted(set.intersection(*(set(r) for r in rows)))
    return {k: [float(np.percentile([r[k] for r in rows], 2.5)), float(np.percentile([r[k] for r in rows], 97.5))] for k in keys}


def fit_evaluate(name: str, feature_name: str, x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, n_classes: int) -> tuple[dict, object, np.ndarray, np.ndarray]:
    estimator, grid = model_spec(name, n_classes)
    if feature_name == "pav_24" and "scale" in estimator.named_steps:
        # The primary PAV specification uses min-max normalization. Keeping the transformer
        # inside the Pipeline ensures its extrema are learned from each training fold only.
        estimator.set_params(scale=MinMaxScaler())
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = "f1_macro" if n_classes == 3 else "roc_auc"
    search = GridSearchCV(estimator, grid, scoring=scoring, cv=inner, n_jobs=-1, refit=True, return_train_score=False)
    started = time.perf_counter()
    search.fit(x[train], y[train])
    threshold_f1 = threshold_sens90 = None
    if n_classes == 2:
        oof = cross_val_predict(clone(search.best_estimator_), x[train], y[train], cv=inner, method="decision_function", n_jobs=-1)
        threshold_f1, threshold_sens90 = choose_threshold(y[train], oof, "f1")
    scores = decision_scores(search.best_estimator_, x[test])
    pred = np.argmax(scores, axis=1) if n_classes == 3 else (scores >= threshold_f1).astype(int)
    metrics = metric_record(y[test], pred, scores, n_classes)
    record = {
        "task_classes": int(n_classes),
        "model": name,
        "feature_set": feature_name,
        "feature_dim": int(x.shape[1]),
        "best_inner_score": float(search.best_score_),
        "best_params": search.best_params_,
        "threshold_f1_oof": threshold_f1,
        "threshold_sensitivity_0_90_oof": threshold_sens90,
        "fit_seconds": float(time.perf_counter() - started),
        "metrics": metrics,
        "sequence_stratified_bootstrap_95_ci": bootstrap_ci(y[test], pred, scores, n_classes),
        "ci_caveat": "Sequence-level descriptive bootstrap; participant-clustered CI was impossible without participant mapping.",
    }
    return record, search.best_estimator_, scores, pred


def save_predictions(path: Path, ids: np.ndarray, labels: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> None:
    d = {"sequence_id": ids, "true_label": labels, "predicted_label": pred}
    if scores.ndim == 1:
        d["decision_score"] = scores
    else:
        for i in range(scores.shape[1]):
            d[f"decision_class_{i}"] = scores[:, i]
    pd.DataFrame(d).to_csv(path, index=False)


def robustness(primary_model, pose: np.ndarray, sil3: np.ndarray, clinical: np.ndarray, y: np.ndarray, test_idx: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    base = pose[test_idx]
    rows = []

    def score_variant(label: str, p: np.ndarray):
        x = np.concatenate([pose_stats(p), sil3[test_idx], clinical_v5(p)], axis=1)
        scores = decision_scores(primary_model, x)
        pred = np.argmax(scores, axis=1)
        m = metric_record(y[test_idx], pred, scores, 3)
        rows.append({"perturbation": label, "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"]})

    score_variant("coordinate_jitter_0", base)
    for level in (0.005, 0.01, 0.02, 0.05):
        p = base.copy()
        p[..., :2] += rng.normal(0, level, size=p[..., :2].shape).astype(np.float32)
        score_variant(f"coordinate_jitter_{level:.3f}_torso", p)
    for frac in (0.10, 0.25, 0.50):
        keep = np.sort(rng.choice(base.shape[1], size=int(round(base.shape[1] * (1 - frac))), replace=False))
        score_variant(f"random_frame_removal_{frac:.2f}", base[:, keep])
        start = int(round((base.shape[1] - len(keep)) / 2))
        contiguous = np.r_[0:start, start + (base.shape[1] - len(keep)):base.shape[1]]
        score_variant(f"contiguous_frame_removal_{frac:.2f}", base[:, contiguous])
    smooth = base.copy()
    smooth[..., :2] = savgol_filter(smooth[..., :2], window_length=11, polyorder=2, axis=1, mode="interp")
    score_variant("savgol_window11_order2", smooth)
    for group, joints in {"mask_face_ears": [0, 1, 2, 3, 4], "mask_shoulders_hips": [5, 6, 11, 12]}.items():
        p = base.copy()
        p[:, :, joints, :2] = 0.0
        p[:, :, joints, 2] = 0.0
        score_variant(group, p)
    return pd.DataFrame(rows)


def data_quality(pose: np.ndarray, classes: np.ndarray) -> tuple[pd.DataFrame, dict]:
    rows = []
    for cls in CLASS_ORDER:
        p = pose[classes == cls]
        for j in range(17):
            conf = p[:, :, j, 2]
            xy = p[:, :, j, :2]
            jitter = np.linalg.norm(np.diff(xy, axis=1), axis=2)
            rows.append(
                {
                    "class": cls,
                    "joint": j,
                    "mean_confidence": float(np.mean(conf)),
                    "confidence_below_0_25_pct": float(100 * np.mean(conf < 0.25)),
                    "confidence_below_0_50_pct": float(100 * np.mean(conf < 0.50)),
                    "median_frame_jitter_torso": float(np.median(jitter)),
                    "nonfinite_xy_count": int(np.size(xy) - np.isfinite(xy).sum()),
                }
            )
    audit = {
        "pose_shape": list(pose.shape),
        "nonfinite_total": int(np.size(pose) - np.isfinite(pose).sum()),
        "confidence_min": float(pose[..., 2].min()),
        "confidence_max": float(pose[..., 2].max()),
    }
    return pd.DataFrame(rows), audit


@njit(cache=True)
def _dtw(a, b, window):
    n, m = len(a), len(b)
    inf = 1e30
    prev = np.full(m + 1, inf)
    curr = np.full(m + 1, inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr[:] = inf
        lo, hi = max(1, i - window), min(m, i + window)
        for j in range(lo, hi + 1):
            cost = np.sum((a[i - 1] - b[j - 1]) ** 2)
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev
    return np.sqrt(prev[m])


@njit(parallel=True, cache=True)
def _dtw_matrix(query, templates, window):
    out = np.empty((len(query), len(templates)))
    for i in prange(len(query)):
        for j in range(len(templates)):
            out[i, j] = _dtw(query[i], templates[j], window)
    return out


def dtw_signals(pose: np.ndarray, steps: int = 25) -> np.ndarray:
    idx = np.linspace(0, pose.shape[1] - 1, steps).round().astype(int)
    p = pose[:, idx]
    ls, rs = p[:, :, KP["left_shoulder"]], p[:, :, KP["right_shoulder"]]
    lh, rh = p[:, :, KP["left_hip"]], p[:, :, KP["right_hip"]]
    return np.stack([ls[..., 1] - rs[..., 1], lh[..., 1] - rh[..., 1], (ls[..., 0] + rs[..., 0]) / 2, (lh[..., 0] + rh[..., 0]) / 2], axis=2).astype(np.float32)


def balanced_templates(indices: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    per = min(np.sum(y[indices] == c) for c in np.unique(y[indices]))
    return np.concatenate([rng.choice(indices[y[indices] == c], per, replace=False) for c in np.unique(y[indices])])


def run_dtw(pose: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:
    signals = dtw_signals(pose)
    mean, sd = signals[train].mean((0, 1), keepdims=True), signals[train].std((0, 1), keepdims=True) + 1e-6
    signals = (signals - mean) / sd
    fit_rel, val_rel = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(train, y[train]))
    fit, val = train[fit_rel], train[val_rel]
    rng = np.random.default_rng(SEED)
    templates = balanced_templates(fit, y, rng)
    best = None
    started = time.perf_counter()
    for window in (2, 4):
        dist = _dtw_matrix(signals[val], signals[templates], window)
        for k in (1, 3, 5, 7):
            nearest = np.argsort(dist, axis=1)[:, :k]
            pred = np.array([np.bincount(y[templates][row], minlength=3).argmax() for row in nearest])
            value = f1_score(y[val], pred, average="macro")
            if best is None or value > best[0]:
                best = (value, window, k)
    templates = balanced_templates(train, y, rng)
    dist = _dtw_matrix(signals[test], signals[templates], best[1])
    nearest = np.argsort(dist, axis=1)[:, :best[2]]
    pred = np.array([np.bincount(y[templates][row], minlength=3).argmax() for row in nearest])
    inv = 1.0 / (dist[np.arange(len(test))[:, None], nearest] + 1e-6)
    scores = np.zeros((len(test), 3))
    for i in range(len(test)):
        for weight, lab in zip(inv[i], y[templates][nearest[i]]):
            scores[i, lab] += weight
    return {
        "task_classes": 3,
        "model": "DTW-kNN",
        "feature_set": "25-step shoulder/hip trajectories",
        "best_validation_macro_f1": float(best[0]),
        "warping_window": int(best[1]),
        "k": int(best[2]),
        "templates": int(len(templates)),
        "template_rule": "class-balanced random subset of training sequences only",
        "elapsed_seconds_including_tuning": float(time.perf_counter() - started),
        "metrics": metric_record(y[test], pred, scores, 3),
    }


def grouped_permutation(model, x: np.ndarray, y: np.ndarray, groups: dict[str, list[int]], reps: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    base = f1_score(y, model.predict(x), average="macro")
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(reps):
            xp = x.copy()
            order = rng.permutation(len(x))
            xp[:, cols] = xp[order][:, cols]
            drops.append(base - f1_score(y, model.predict(xp), average="macro"))
        rows.append({"group": name, "mean_macro_f1_decrease": float(np.mean(drops)), "sd": float(np.std(drops, ddof=1)), "repetitions": reps})
    return pd.DataFrame(rows).sort_values("mean_macro_f1_decrease", ascending=False)


def main() -> None:
    np.random.seed(SEED)
    ids, _, classes, pose, cached, cache_meta = load_cache()
    ids, classes = ids.astype(str), classes.astype(str)
    y3 = np.array([CLASS_TO_INT[c] for c in classes], dtype=int)
    train_ids, test_ids = load_official_partition()
    train = np.where(np.isin(ids, train_ids))[0]
    test = np.where(np.isin(ids, test_ids))[0]
    if set(ids[train]) & set(ids[test]) or len(train) + len(test) != len(ids):
        raise RuntimeError("Sequence partition coverage/disjointness failed")

    features, names = assemble_features(pose, cached)
    np.savez_compressed(OUT / "v8_features.npz", **features)
    (OUT / "feature_names.json").write_text(json.dumps(names, indent=2), encoding="utf-8")

    qdf, qaudit = data_quality(pose, classes)
    qdf.to_csv(OUT / "data_quality_by_joint_class.csv", index=False)
    (OUT / "data_quality_summary.json").write_text(json.dumps(qaudit, indent=2), encoding="utf-8")

    manifest = {
        "seed": SEED,
        "protocol": "published Scoliosis1K_118 sequence partition; inner 5-fold stratified tuning",
        "participant_mapping": "unavailable",
        "partition": partition_summary(train_ids, test_ids),
        "cache_meta": cache_meta,
        "software": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count()},
        "hashes": {
            "experiment_script": sha256(Path(__file__)),
            "partition_loader": sha256(ROOT / "data" / "partition.py"),
            "cache_builder": sha256(ROOT / "data" / "build_cache.py"),
            "partition": sha256(ROOT / "data" / "Scoliosis1K_118.json"),
        },
        "unavailable_inputs": ["participant mapping", "raw RGB videos", "independent external cohort"],
    }
    (CFG / "v8_experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    experiments = [
        ("rbf_svm", "pose_mean_51"), ("rbf_svm", "pose_mean_sd_102"),
        ("rbf_svm", "silhouette_3"), ("rbf_svm", "clinical_5"),
        ("rbf_svm", "pose_silhouette_105"), ("rbf_svm", "spinetrace_110"),
        ("rbf_svm", "pav_24"), ("logistic", "spinetrace_110"),
        ("linear_svm", "spinetrace_110"), ("random_forest", "spinetrace_110"),
        ("hist_gradient_boosting", "spinetrace_110"),
    ]
    all_records = []
    primary_model = None
    primary_scores = primary_pred = None
    for model_name, feature_name in experiments:
        print(f"[three-class] {model_name} / {feature_name}", flush=True)
        rec, fitted, scores, pred = fit_evaluate(model_name, feature_name, features[feature_name], y3, train, test, 3)
        all_records.append(rec)
        stem = f"three_class__{model_name}__{feature_name}"
        joblib.dump(fitted, OUT / f"{stem}.joblib")
        save_predictions(OUT / f"{stem}__predictions.csv", ids[test], y3[test], pred, scores)
        if model_name == "rbf_svm" and feature_name == "spinetrace_110":
            primary_model, primary_scores, primary_pred = fitted, scores, pred

    # Secondary binary tasks are intentionally not used to define the paper's primary claim.
    for task, mask, ybinary in [
        ("referral_positive_or_neutral_vs_negative", np.ones(len(ids), dtype=bool), (classes != "negative").astype(int)),
        ("legacy_positive_vs_negative", classes != "neutral", (classes == "positive").astype(int)),
    ]:
        tr, te = train[mask[train]], test[mask[test]]
        for feature_name in ("spinetrace_110", "pav_24"):
            print(f"[{task}] rbf_svm / {feature_name}", flush=True)
            rec, fitted, scores, pred = fit_evaluate("rbf_svm", feature_name, features[feature_name], ybinary, tr, te, 2)
            rec["task"] = task
            all_records.append(rec)
            stem = f"{task}__rbf_svm__{feature_name}"
            joblib.dump(fitted, OUT / f"{stem}.joblib")
            save_predictions(OUT / f"{stem}__predictions.csv", ids[te], ybinary[te], pred, scores)

    print("[three-class] DTW-kNN", flush=True)
    dtw = run_dtw(pose, y3, train, test)
    all_records.append(dtw)
    (OUT / "experiments.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")

    sil3 = features["silhouette_3"]
    robustness(primary_model, pose, sil3, features["clinical_5"], y3, test).to_csv(OUT / "robustness_primary.csv", index=False)
    groups = {
        "pose_means": list(range(0, 51)),
        "pose_temporal_sds": list(range(51, 102)),
        "silhouette": list(range(102, 105)),
        "clinical_postural": list(range(105, 110)),
        "coordinates": [i for i in range(102) if i % 3 != 2],
        "confidence": [i for i in range(102) if i % 3 == 2],
        "face_and_ears": [base + j * 3 + c for base in (0, 51) for j in range(5) for c in range(3)],
    }
    grouped_permutation(primary_model, features["spinetrace_110"][test], y3[test], groups).to_csv(OUT / "grouped_permutation_importance.csv", index=False)

    # Individual repeated permutation importance without claiming RBF coefficients.
    rng = np.random.default_rng(SEED)
    base_f1 = f1_score(y3[test], primary_model.predict(features["spinetrace_110"][test]), average="macro")
    individual = []
    x_test = features["spinetrace_110"][test]
    for col, name in enumerate(names["spinetrace_110"]):
        drops = []
        for _ in range(30):
            xp = x_test.copy(); xp[:, col] = xp[rng.permutation(len(xp)), col]
            drops.append(base_f1 - f1_score(y3[test], primary_model.predict(xp), average="macro"))
        individual.append({"feature": name, "mean_macro_f1_decrease": float(np.mean(drops)), "sd": float(np.std(drops, ddof=1)), "repetitions": 30})
    pd.DataFrame(individual).sort_values("mean_macro_f1_decrease", ascending=False).to_csv(OUT / "individual_permutation_importance.csv", index=False)

    # Descriptor/scoring latency only. Acquisition and upstream vision stages are unavailable.
    feature_times, score_times = [], []
    for idx in test[:200]:
        t0 = time.perf_counter(); row = np.concatenate([pose_stats(pose[idx:idx+1]), sil3[idx:idx+1], clinical_v5(pose[idx:idx+1])], axis=1); feature_times.append((time.perf_counter()-t0)*1000)
        t0 = time.perf_counter(); primary_model.decision_function(row); score_times.append((time.perf_counter()-t0)*1000)
    runtime = {
        "scope": "cached normalized pose plus cached silhouette descriptors; not end-to-end",
        "feature_construction_ms_median": float(np.median(feature_times)),
        "feature_construction_ms_iqr": [float(np.percentile(feature_times, 25)), float(np.percentile(feature_times, 75))],
        "scaling_plus_svm_ms_median": float(np.median(score_times)),
        "scaling_plus_svm_ms_iqr": [float(np.percentile(score_times, 25)), float(np.percentile(score_times, 75))],
        "repetitions": len(feature_times),
        "excluded": ["video acquisition", "video decoding", "ViTPose", "silhouette extraction"],
        "model_file_bytes": int((OUT / "three_class__rbf_svm__spinetrace_110.joblib").stat().st_size),
    }
    (OUT / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    print("v8 empirical audit complete", flush=True)


if __name__ == "__main__":
    main()
