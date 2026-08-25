"""Three-class ST-GCN adaptation on the same Scoliosis1K sequence partition.

This is an auditable task adaptation, not a claim of reproducing the original ST-GCN action-
recognition benchmark. Confidence is retained as the third input channel. Epoch selection uses
only a stratified validation carve-out from TRAIN_SET; TEST_SET is evaluated after selection.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_cache import load_cache
from data.partition import load_official_partition, partition_summary
from code.run_v8_experiments import CLASS_TO_INT, metric_record, save_predictions

OUT = ROOT / "results"
SEEDS = [0, 1, 2]


def adjacency() -> torch.Tensor:
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
        (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
        (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
    ]
    a = np.eye(17, dtype=np.float32)
    for i, j in edges:
        a[i, j] = a[j, i] = 1.0
    degree = a.sum(1)
    d = np.diag(1.0 / np.sqrt(degree))
    return torch.from_numpy(d @ a @ d)


class STBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, a: torch.Tensor, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("a", a)
        self.spatial = nn.Conv2d(cin, cout, 1, bias=False)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0), bias=False),
            nn.BatchNorm2d(cout), nn.Dropout(dropout),
        )
        if cin == cout and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1), bias=False), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.residual(x)
        x = torch.einsum("bctv,vw->bctw", x, self.a)
        x = self.spatial(x)
        return self.relu(self.temporal(x) + residual)


class SmallSTGCN(nn.Module):
    def __init__(self):
        super().__init__()
        a = adjacency()
        self.input_bn = nn.BatchNorm2d(3)
        self.blocks = nn.Sequential(STBlock(3, 32, 1, a), STBlock(32, 64, 2, a), STBlock(64, 128, 2, a))
        self.head = nn.Linear(128, 3)

    def forward(self, x):
        x = self.blocks(self.input_bn(x))
        return self.head(x.mean(dim=(2, 3)))


def evaluate(model, loader, device):
    model.eval(); ys, logits = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device, non_blocking=True))
            ys.append(y.numpy()); logits.append(out.cpu().numpy())
    return np.concatenate(ys), np.concatenate(logits)


def main() -> None:
    ids, _, classes, pose, _, _ = load_cache()
    ids, classes = ids.astype(str), classes.astype(str)
    y = np.array([CLASS_TO_INT[c] for c in classes], dtype=np.int64)
    train_ids, test_ids = load_official_partition()
    train_idx = np.where(np.isin(ids, train_ids))[0]
    test_idx = np.where(np.isin(ids, test_ids))[0]
    # N,T,V,C -> N,C,T,V
    x = np.transpose(pose.astype(np.float32), (0, 3, 1, 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []

    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, stratify=y[train_idx], random_state=seed)
        gen = torch.Generator().manual_seed(seed)
        fit_loader = DataLoader(TensorDataset(torch.from_numpy(x[fit_idx]), torch.from_numpy(y[fit_idx])), batch_size=64, shuffle=True, generator=gen, num_workers=0, pin_memory=device.type == "cuda")
        val_loader = DataLoader(TensorDataset(torch.from_numpy(x[val_idx]), torch.from_numpy(y[val_idx])), batch_size=128, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        test_loader = DataLoader(TensorDataset(torch.from_numpy(x[test_idx]), torch.from_numpy(y[test_idx])), batch_size=128, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
        model = SmallSTGCN().to(device)
        counts = np.bincount(y[fit_idx], minlength=3)
        weights = torch.tensor(len(fit_idx) / (3 * counts), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_f1, best_epoch, best_state, patience = -1.0, 0, None, 0
        started = time.perf_counter()
        for epoch in range(1, 81):
            model.train()
            for xb, yb in fit_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    logits = model(xb); loss = loss_fn(logits, yb)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            scheduler.step()
            vy, vlogits = evaluate(model, val_loader, device)
            vf1 = f1_score(vy, vlogits.argmax(1), average="macro")
            if vf1 > best_f1 + 1e-5:
                best_f1, best_epoch = float(vf1), epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                patience = 0
            else:
                patience += 1
            if patience >= 15:
                break
        model.load_state_dict(best_state); model.to(device)
        ty, tlogits = evaluate(model, test_loader, device)
        pred = tlogits.argmax(1)
        metrics = metric_record(ty, pred, tlogits, 3)
        state_path = OUT / f"stgcn_adaptation_seed{seed}.pt"
        torch.save(best_state, state_path)
        save_predictions(OUT / f"stgcn_adaptation_seed{seed}__predictions.csv", ids[test_idx], ty, pred, tlogits)

        # Model-only batch-1 latency after warm-up; excludes data transfer and preprocessing.
        sample = torch.from_numpy(x[test_idx[:1]]).to(device)
        for _ in range(20): model(sample)
        if device.type == "cuda": torch.cuda.synchronize()
        lat = []
        for _ in range(100):
            t0 = time.perf_counter(); model(sample)
            if device.type == "cuda": torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
        records.append({
            "seed": seed, "best_validation_macro_f1": best_f1, "best_epoch": best_epoch,
            "metrics": metrics, "training_seconds": float(time.perf_counter() - started),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "model_only_batch1_ms_median": float(np.median(lat)),
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "confidence_handling": "retained as third input channel",
            "model_scope": "task-specific compact ST-GCN adaptation; not the original action-recognition benchmark",
            "flops": "not reported because no independently validated counter was available",
        })
        print(seed, best_epoch, metrics["macro_f1"], flush=True)

    summary = {}
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "macro_ovr_auc", "class_0_recall", "class_1_recall", "class_2_recall"):
        vals = [r["metrics"][key] for r in records]
        summary[key] = {"mean": float(np.mean(vals)), "sd_optimization_seeds": float(np.std(vals, ddof=1))}
    payload = {
        "partition": partition_summary(train_ids, test_ids),
        "participant_mapping": "unavailable; sequence-level partition only",
        "seeds": records,
        "summary": summary,
        "uncertainty_note": "SD across optimization seeds on one fixed test set is not an independent-sample confidence interval.",
    }
    (OUT / "stgcn_adaptation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
