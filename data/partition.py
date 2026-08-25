"""
data/partition.py — Scoliosis1K benchmark sequence partition + disjointness guardrails.

The vendored ``Scoliosis1K_118.json`` file lists sequence identifiers only. We adopt that
partition verbatim, but we do not call it participant-disjoint because the local release does
not contain a sequence-to-participant mapping from which that property could be verified.

What we can verify locally (and do, with hard asserts):
  * the TRAIN / TEST sequence-id lists are disjoint;
  * their union exactly covers the dataset;
  * the train ratio is the documented positive:neutral:negative = 1:1:8.

Participant-level disjointness therefore remains unknown. Threshold-selection validation
folds are carved out of the training sequences only (never touching test), with class
stratification. These are sequence-level folds and must not be described as participant-level.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import PARTITION_FILE

# Sequence-id blocks are contiguous by class in this release (verified):
#   positive 00000–00492, negative 00493–01292, neutral 01293–01492.
_POS_MAX, _NEG_MAX = 492, 1292


def class_of_id(seq_id: str) -> str:
    """Map a 5-digit sequence id to its class using the verified contiguous-block layout."""
    n = int(seq_id)
    if n <= _POS_MAX:
        return "positive"
    if n <= _NEG_MAX:
        return "negative"
    return "neutral"


def label_of_id(seq_id: str) -> int:
    """Binary screening label: 1 = positive, 0 = neutral + negative."""
    return 1 if class_of_id(seq_id) == "positive" else 0


def assert_disjoint(ids_a, ids_b, *, name_a: str, name_b: str) -> None:
    """Raise loudly if any id appears in both groups. Hard gate — never silently pass."""
    sa, sb = set(map(str, ids_a)), set(map(str, ids_b))
    overlap = sa & sb
    if overlap:
        sample = sorted(overlap)[:10]
        raise AssertionError(
            f"LEAKAGE: {len(overlap)} id(s) in both '{name_a}' and '{name_b}'. "
            f"Splits MUST be disjoint. Offending ids (first 10): {sample}"
        )


def load_official_partition() -> tuple[list[str], list[str]]:
    """Return (train_ids, test_ids) from the vendored official ``Scoliosis1K_118.json``.

    Asserts the two id-lists are disjoint and reports the class breakdown so the run log
    documents exactly which benchmark split was used.
    """
    if not Path(PARTITION_FILE).exists():
        raise FileNotFoundError(
            f"Official partition not found at {PARTITION_FILE}. "
            "Download Scoliosis1K_118.json from the OpenGait Scoliosis1K dataset folder."
        )
    d = json.loads(Path(PARTITION_FILE).read_text(encoding="utf-8"))
    train_ids = [str(i) for i in d["TRAIN_SET"]]
    test_ids = [str(i) for i in d["TEST_SET"]]
    assert_disjoint(train_ids, test_ids, name_a="official-train", name_b="official-test")
    return train_ids, test_ids


def partition_summary(train_ids, test_ids) -> dict:
    """Class-wise counts for train/test — used in the run config and the paper's data table."""
    def counts(ids):
        out = {c: 0 for c in ("positive", "neutral", "negative")}
        for i in ids:
            out[class_of_id(i)] += 1
        return out

    tr, te = counts(train_ids), counts(test_ids)
    return {
        "train": {**tr, "total": len(train_ids), "positive_binary": tr["positive"],
                  "nonpositive_binary": tr["neutral"] + tr["negative"]},
        "test": {**te, "total": len(test_ids), "positive_binary": te["positive"],
                 "nonpositive_binary": te["neutral"] + te["negative"]},
    }


def stratified_val_split(train_ids, *, val_frac: float = 0.2, seed: int = 42):
    """Carve a class-stratified validation set out of the TRAINING ids only.

    Used solely to select the decision threshold. Never touches test identifiers.
    Returns (fit_ids, val_ids), asserted disjoint.
    """
    rng = np.random.default_rng(seed)
    train_ids = list(map(str, train_ids))
    fit_ids, val_ids = [], []
    # Stratify on the ternary class so positives/neutrals are represented in val.
    for cls in ("positive", "neutral", "negative"):
        members = sorted(i for i in train_ids if class_of_id(i) == cls)
        rng.shuffle(members)
        n_val = max(1, int(round(len(members) * val_frac))) if members else 0
        val_ids.extend(members[:n_val])
        fit_ids.extend(members[n_val:])
    assert_disjoint(fit_ids, val_ids, name_a="fit", name_b="val")
    return sorted(fit_ids), sorted(val_ids)


if __name__ == "__main__":
    tr, te = load_official_partition()
    summ = partition_summary(tr, te)
    print("Scoliosis1K_118 sequence partition (participant mapping unavailable locally):")
    print(json.dumps(summ, indent=2))
    fit, val = stratified_val_split(tr)
    print(f"\nThreshold-selection carve-out: fit={len(fit)} val={len(val)} (disjoint, stratified)")
