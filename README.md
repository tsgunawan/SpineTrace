# SpineTrace

SpineTrace is a reproducible, sequence-level research baseline for video-derived scoliosis screening. It evaluates released Scoliosis1K ViTPose and silhouette sequences with temporal pose statistics, silhouette controls, postural controls, PAV, classical classifiers, and a compact ST-GCN adaptation.

This repository supports the manuscript's audited v8 results. It is not a diagnostic device, does not estimate Cobb angle, and must not be used for autonomous referral or clinical decision-making.

## What is included

- `code/`: experiments, feature-removal checks, ST-GCN adaptation, and figure generation.
- `data/`: release loader, cache builder, and the vendored sequence partition file.
- `configs/`: experiment manifest.
- `results/`: CSV/JSON outputs used by the manuscript. Fitted models are intentionally omitted from the public upload package; rerunning the scripts recreates them.
- `figures/`: the six manuscript figures and editable TikZ source for Figure 1.

The Scoliosis1K pose/silhouette files, raw RGB video, participant mapping, and cache files are not redistributed. Obtain the data through the Scoliosis1K project agreement and comply with its terms.

## Installation

Create an environment with Python 3.10, then install the core dependencies:

```bash
pip install -r requirements.txt
```

Install a PyTorch build appropriate for your CPU/CUDA platform before running the ST-GCN script.

Place authorized source data at:

```text
dataset/Scoliosis1K-pose-pkl/
dataset/Scoliosis1K-sil-pkl/
```

Build the local cache and reproduce the analyses:

```bash
python -m data.build_cache --force
python code/run_v8_experiments.py
python code/run_v8_feature_removal.py
python code/run_v8_stgcn.py
python code/make_v8_figures.py
```

The primary task is three-class classification (negative, neutral, positive) on the supplied 744/749 **sequence** partition. The local release has no sequence-to-participant mapping; results are not participant-level or external-validation evidence.

## Citation and license

Please cite the associated manuscript and the Scoliosis1K dataset when using this code. This repository is released under the [MIT License](LICENSE).

Repository target: <https://github.com/tsgunawan/SpineTrace>
