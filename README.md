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

## Data access and preparation

1. Read the [official Scoliosis1K project page](https://zhouzi180.github.io/Scoliosis1K/) and download the [dataset release agreement](https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf).
2. Sign the agreement and request access from the dataset administrators as instructed on the official project page. The release password is supplied only after approval.
3. Download the official [Google Drive release](https://drive.google.com/drive/folders/1sotfrpZrYjMWZAZFSwhC9CHWtFJBDIEh?usp=sharing). For this repository, download the privacy-preserving pickle archives `Scoliosis1K-pose-pkl.zip` and `Scoliosis1K-sil-pkl.zip`; raw RGB archives are not required.
4. Extract the archives while preserving their directory trees. The expected layout is:

```text
SpineTrace/
└── dataset/
    ├── Scoliosis1K-pose-pkl/
    │   └── <identity>/<class>/<view>.pkl
    └── Scoliosis1K-sil-pkl/
        └── <identity>/<class>/<view>.pkl
```

For macOS/Linux, after you receive the password:

```bash
unzip -P <password> Scoliosis1K-pose-pkl.zip -d dataset
unzip -P <password> Scoliosis1K-sil-pkl.zip -d dataset
```

On Windows, use 7-Zip or another archive tool to extract both archives into `dataset/` with the original folder names intact. The official [OpenGait Scoliosis1K guide](https://github.com/ShiqiYu/OpenGait/blob/master/datasets/Scoliosis1K/README.md) documents the archive layout. Do not upload, redistribute, or commit the downloaded data.

## Installation

Create an environment with Python 3.10, then install the core dependencies:

```bash
pip install -r requirements.txt
```

Install a PyTorch build appropriate for your CPU/CUDA platform before running the ST-GCN script.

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

If you use this code, please cite the SpineTrace manuscript and the Scoliosis1K dataset papers. The SpineTrace citation will be updated with its DOI after publication.

```bibtex
@article{gunawan2026spinetrace,
  title   = {SpineTrace: Interpretable Video-Based Scoliosis Screening with Temporal Pose and Clinical Skeleton Features},
  author  = {Gunawan, Teddy Surya and Asri, Siti Aishah Sofea and Kartiwi, Mira and Abdul Malik, Noreha and Mahfoodz, Ahmad Hud and Wahab, Mohd Ghaddafi},
  year    = {2026},
  note    = {Manuscript under review},
  url     = {https://github.com/tsgunawan/SpineTrace}
}

@inproceedings{zhou2024gait,
  title     = {Gait Patterns as Biomarkers: A Video-Based Approach for Classifying Scoliosis},
  author    = {Zhou, Zirui and Liang, Junhao and Peng, Zizhao and Fan, Chao and An, Fengwei and Yu, Shiqi},
  booktitle = {International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages     = {284--294},
  year      = {2024}
}

@inproceedings{zhou2025pose,
  title     = {Pose as Clinical Prior: Learning Dual Representations for Scoliosis Screening},
  author    = {Zhou, Zirui and Peng, Zizhao and Jin, Dongyang and Fan, Chao and An, Fengwei and Yu, Shiqi},
  booktitle = {International Conference on Medical Image Computing and Computer-Assisted Intervention},
  year      = {2025}
}
```

This repository is released under the [MIT License](LICENSE).

Repository target: <https://github.com/tsgunawan/SpineTrace>
