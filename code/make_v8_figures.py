"""Generate publication figures directly from v8 results and released pose/silhouette inputs."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.build_cache import load_cache
from data.load_scoliosis1k import index_clips
from data.partition import load_official_partition

OUT = ROOT / "figures"
RES = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = ["#355C7D", "#F2A65A", "#5B8C5A"]
LABELS = ["Negative", "Neutral", "Positive"]
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6)]


def save(fig, name, width=7.0):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.axis("off")
    boxes = [
        (0.02, "Released video-derived input\nViTPose + silhouette"),
        (0.22, "Audited representation\npose ÃŽÂ¼/ÃÆ’; silhouette; PAV;\nv5 postural variables"),
        (0.46, "Training-only selection\nscaling + inner 5-fold tuning\n+ OOF binary threshold"),
        (0.70, "Locked sequence test\nthree-class primary\n+ secondary mappings"),
        (0.88, "Critical audits\nneutral cases; noise;\nattribution; runtime"),
    ]
    widths = [0.16, 0.20, 0.20, 0.15, 0.11]
    for (x, text), w in zip(boxes, widths):
        ax.add_patch(plt.Rectangle((x, 0.33), w, 0.38, facecolor="#EDF3F8", edgecolor="#355C7D", lw=1.4))
        ax.text(x+w/2, 0.52, text, ha="center", va="center", fontsize=8.5)
    for i in range(4):
        x1 = boxes[i][0] + widths[i]; x2 = boxes[i+1][0]
        ax.annotate("", (x2-0.006, 0.52), (x1+0.006, 0.52), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.4))
    ax.text(0.5, 0.14, "Participant mapping and raw RGB video unavailable Ã¢â€ â€™ no participant-level or MediaPipe end-to-end claim", ha="center", color="#8B2E2E", fontsize=8.5)
    save(fig, "Figure 1.png")


def qualitative():
    ids, _, classes, pose, _, _ = load_cache(); ids, classes = ids.astype(str), classes.astype(str)
    _, test_ids = load_official_partition(); test_idx = np.where(np.isin(ids, test_ids))[0]
    files = {
        "Pose ÃŽÂ¼+SD RBF": RES / "three_class__rbf_svm__pose_mean_sd_102__predictions.csv",
        "Full 110-D RBF": RES / "three_class__rbf_svm__spinetrace_110__predictions.csv",
        "PAV-RBF": RES / "three_class__rbf_svm__pav_24__predictions.csv",
        "ST-GCN": RES / "stgcn_adaptation_seed1__predictions.csv",
    }
    preds = {k: pd.read_csv(v).set_index("sequence_id") for k, v in files.items()}
    # Preserve leading zeros lost by CSV parsing.
    for k, frame in preds.items(): frame.index = frame.index.map(lambda x: f"{int(x):05d}")
    candidates = []
    for true in range(3):
        subset = [i for i in test_idx if classes[i] == LABELS[true].lower()]
        def desirability(i):
            sid = ids[i]
            ps = [int(preds[k].loc[sid, "predicted_label"]) for k in preds]
            disagreement = len(set(ps))
            correct_pose = int(ps[0] == true)
            failure_full = int(ps[1] != true)
            return (disagreement, correct_pose, failure_full)
        candidates.append(max(subset, key=desirability))
    recs, _ = index_clips(verbose=False); paths = {r.seq_id: r.sil_path for r in recs}
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.2), gridspec_kw={"width_ratios": [1, 1.1, 1.65]})
    for row, idx in enumerate(candidates):
        sid = ids[idx]
        with open(paths[sid], "rb") as f: sil = np.asarray(pickle.load(f))
        axes[row,0].imshow(sil[len(sil)//2] > 0, cmap="gray", vmin=0, vmax=1)
        axes[row,0].set_title(f"Sequence {sid}\nTrue: {LABELS[row]}", fontsize=10)
        axes[row,0].axis("off")
        p = pose[idx]
        for frame, alpha in zip(np.linspace(0, len(p)-1, 7).round().astype(int), np.linspace(.08,.28,7)):
            xy = p[frame,:,:2]
            for a,b in EDGES: axes[row,1].plot(xy[[a,b],0], -xy[[a,b],1], color="#5B8C5A", alpha=alpha, lw=1)
        xy = p.mean(0)[:,:2]
        for a,b in EDGES: axes[row,1].plot(xy[[a,b],0], -xy[[a,b],1], color="#173F5F", lw=2)
        axes[row,1].scatter(xy[:,0], -xy[:,1], s=12, color="#F26419", zorder=3)
        axes[row,1].set_aspect("equal"); axes[row,1].axis("off"); axes[row,1].set_title("Normalized gait skeleton\n(ghost frames + temporal mean)", fontsize=10)
        algs = list(preds)
        for j, alg in enumerate(algs):
            values = preds[alg].loc[sid, ["decision_class_0","decision_class_1","decision_class_2"]].to_numpy(float)
            values = softmax(values)
            left = 0
            for c in range(3):
                axes[row,2].barh(j, values[c], left=left, color=COLORS[c], height=.62)
                left += values[c]
        axes[row,2].set_yticks(range(len(algs)), algs, fontsize=8)
        axes[row,2].set_xlim(0,1); axes[row,2].set_xlabel("Relative decision support (softmax of logits)", fontsize=8)
        axes[row,2].invert_yaxis(); axes[row,2].grid(axis="x", alpha=.2)
    handles = [plt.Rectangle((0,0),1,1,color=c) for c in COLORS]
    fig.legend(handles, LABELS, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0,0.04,1,1))
    save(fig, "Figure 2.png")


def confusion():
    d = json.load(open(RES / "experiments.json", encoding="utf-8"))
    rec = next(r for r in d if r["model"]=="rbf_svm" and r["feature_set"]=="pose_mean_sd_102" and not r.get("task"))
    cm = np.array(rec["metrics"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2,4.5)); im=ax.imshow(cm,cmap="Blues")
    for i in range(3):
        for j in range(3): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black",fontsize=12)
    ax.set_xticks(range(3),LABELS); ax.set_yticks(range(3),LABELS); ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    fig.colorbar(im,ax=ax,fraction=.046); fig.tight_layout(); save(fig,"Figure 3.png")


def performance_two_rows():
    d=json.load(open(RES/"experiments.json",encoding="utf-8")); st=json.load(open(RES/"stgcn_adaptation.json",encoding="utf-8"))["summary"]
    wanted=[("Pose ÃŽÂ¼", "pose_mean_51"),("Pose ÃŽÂ¼+SD","pose_mean_sd_102"),("Pose+silhouette","pose_silhouette_105"),("Full 110-D","spinetrace_110"),("PAV","pav_24"),("DTW-kNN","25-step shoulder/hip trajectories")]
    records=[]
    for label,key in wanted:
        r=next(x for x in d if x["feature_set"]==key and x["model"] in ("rbf_svm","DTW-kNN") and not x.get("task")); records.append((label,r["metrics"]))
    records.append(("ST-GCN adapt.",{k:v["mean"] for k,v in st.items()}))
    fig,axes=plt.subplots(2,1,figsize=(8.2,7.0),sharex=True)
    x=np.arange(len(records)); width=.24
    for off,key,label,color in [(-width,"macro_f1","Macro-F1",COLORS[0]),(0,"balanced_accuracy","Balanced accuracy",COLORS[1]),(width,"accuracy","Accuracy",COLORS[2])]:
        axes[0].bar(x+off,[m[key] for _,m in records],width,label=label,color=color)
    for off,key,label,color in [(-width,"class_0_recall","Negative recall",COLORS[0]),(0,"class_1_recall","Neutral recall",COLORS[1]),(width,"class_2_recall","Positive recall",COLORS[2])]:
        axes[1].bar(x+off,[m[key] for _,m in records],width,label=label,color=color)
    for ax in axes: ax.set_ylim(0,1); ax.grid(axis="y",alpha=.25); ax.legend(ncol=3,fontsize=8,loc="upper center")
    axes[0].set_ylabel("Overall metric"); axes[1].set_ylabel("Class recall"); axes[1].set_xticks(x,[r[0] for r in records],rotation=20,ha="right")
    fig.tight_layout(); save(fig,"Figure 4.png")


def robustness():
    d=pd.read_csv(RES/"robustness_primary.csv")
    jit=d[d.perturbation.str.startswith("coordinate_jitter")].copy(); jit["level"]=[0,.005,.01,.02,.05]
    rand=d[d.perturbation.str.startswith("random_frame")].copy(); rand["level"]=[.10,.25,.50]
    cont=d[d.perturbation.str.startswith("contiguous")].copy(); cont["level"]=[.10,.25,.50]
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.5))
    axes[0].plot(jit.level*100,jit.macro_f1,"o-",color=COLORS[0]); axes[0].set(xlabel="Gaussian jitter (% torso length)",ylabel="Macro-F1",ylim=(0,0.75))
    axes[1].plot(rand.level*100,rand.macro_f1,"o-",label="Random",color=COLORS[1]); axes[1].plot(cont.level*100,cont.macro_f1,"s-",label="Contiguous",color=COLORS[2]); axes[1].set(xlabel="Frames removed (%)",ylabel="Macro-F1",ylim=(0,0.75)); axes[1].legend()
    for ax in axes: ax.grid(alpha=.25)
    fig.tight_layout(); save(fig,"Figure 5.png")


def importance():
    g=pd.read_csv(RES/"grouped_permutation_importance.csv"); ind=pd.read_csv(RES/"individual_permutation_importance.csv").head(15).iloc[::-1]
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.8),gridspec_kw={"width_ratios":[1,1.25]})
    gg=g.iloc[::-1]; axes[0].barh(gg.group,gg.mean_macro_f1_decrease,xerr=gg.sd,color="#355C7D",alpha=.9); axes[0].set_xlabel("Macro-F1 decrease")
    axes[1].barh(ind.feature,ind.mean_macro_f1_decrease,xerr=ind.sd,color="#F2A65A",alpha=.9); axes[1].set_xlabel("Macro-F1 decrease")
    for ax in axes: ax.grid(axis="x",alpha=.22)
    fig.tight_layout(); save(fig,"Figure 6.png")


def manifest():
    rows=[]
    for p in [OUT / f"Figure {number}.png" for number in range(1, 7)]:
        with Image.open(p) as im:
            dpi=im.info.get("dpi",(None,None)); rows.append({"file":p.name,"width_px":im.width,"height_px":im.height,"dpi_x":dpi[0],"dpi_y":dpi[1],"source":"code/make_v8_figures.py" if p.name!="Figure 1.png" else "figures/Figure_1_workflow.tex (compiled TikZ render)"})
    pd.DataFrame(rows).to_csv(OUT/"figure_manifest.csv",index=False)


if __name__=="__main__":
    pipeline(); qualitative(); confusion(); performance_two_rows(); robustness(); importance(); manifest()
