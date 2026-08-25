"""Confirmatory feature-removal experiments for the v8 three-class RBF-SVM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_cache import load_cache
from data.partition import load_official_partition
from code.run_v8_experiments import CLASS_TO_INT, assemble_features, fit_evaluate, save_predictions

OUT = ROOT / "results"


def main() -> None:
    ids, _, classes, pose, cached, _ = load_cache()
    ids, classes = ids.astype(str), classes.astype(str)
    y = np.array([CLASS_TO_INT[c] for c in classes])
    train_ids, test_ids = load_official_partition()
    train = np.where(np.isin(ids, train_ids))[0]
    test = np.where(np.isin(ids, test_ids))[0]
    features, names = assemble_features(pose, cached)
    x = features["spinetrace_110"]

    removals = {
        "full_110_reference": np.arange(110),
        "without_confidence": np.array([i for i in range(110) if not (i < 102 and i % 3 == 2)]),
        "without_face_and_ears": np.array([i for i in range(110) if not (i < 102 and (i % 51) // 3 < 5)]),
        "without_silhouette": np.array([i for i in range(110) if i not in range(102, 105)]),
        "without_clinical": np.array([i for i in range(110) if i not in range(105, 110)]),
        "coordinates_only_plus_silhouette_clinical": np.array([i for i in range(110) if not (i < 102 and i % 3 == 2)]),
    }
    records = []
    for name, cols in removals.items():
        print(name, flush=True)
        rec, model, scores, pred = fit_evaluate("rbf_svm", name, x[:, cols], y, train, test, 3)
        rec["retained_columns"] = cols.tolist()
        rec["retained_feature_names"] = [names["spinetrace_110"][i] for i in cols]
        records.append(rec)
        joblib.dump(model, OUT / f"removal__{name}.joblib")
        save_predictions(OUT / f"removal__{name}__predictions.csv", ids[test], y[test], pred, scores)
    (OUT / "feature_removal_experiments.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
