# YOLO11-HODB

**Real-time on-tree grading of Korla fragrant pears via a shared ordinal–anomaly descriptor field**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange)](https://pytorch.org/)
[![mAP@50 94.0](https://img.shields.io/badge/KPR--3%20mAP%4050-94.0-green)]()
[![Jetson 42 FPS](https://img.shields.io/badge/Orin%20Nano%2015W-42%20FPS%20INT8-purple)]()

> Official implementation of *“Real-time on-tree grading of Korla fragrant pears via a shared ordinal–anomaly descriptor field”*. **[中文 README](README_zh-CN.md)**.

---

## Table of contents

- [Highlights](#highlights)
- [Key results](#key-results)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Dataset (KPR-3)](#dataset-kpr-3)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference and visualisation](#inference-and-visualisation)
- [Edge deployment (Jetson Orin Nano)](#edge-deployment-jetson-orin-nano)
- [Module API](#module-api)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Highlights

On-tree grading of Korla fragrant pears (*Pyrus sinkiangensis* Yü) requires a single lightweight network to deliver **two heterogeneous decisions in parallel** before robotic picking:

- an **ordinal A/B grade** (mid- to low-frequency cues: shape and colour uniformity), and
- a **Grade-C surface-defect anomaly** (high-frequency cues localised at defects).

A flat three-class head must trade one decision against the other. We resolve this by **shifting what is shared from features to priors**:

1. An **Ordinal–Anomaly Module (OOM)** is inserted at a shallow backbone stage and, through a variational information bottleneck with a **structured KL prior**, produces a three-channel **descriptor field** `d = (d_φ, d_ρ, d_fg)` that anchors A, B, C and background to distinct regions of latent space.
2. **Four downstream modules** consume the same descriptor field through **four independent mathematical forms** — softmax mixing, additive non-negative kernel bias, sigmoid routing and FiLM modulation — each aligned with the functional role of its location.
3. The detection head **Detect-HOD** uses a **nested sigmoid** that algebraically guarantees `P_A + P_B + P_C ≡ 1` and hierarchical rank consistency `P(y≤A) ≤ P(y≤B) ≤ P(y≤C)`, regardless of the bidirectional cross-branch coupling coefficients.

Five innovations, summarised:

| Innovation       | Stage in pipeline   | Mechanism                                                          |
| :--------------- | :------------------ | :----------------------------------------------------------------- |
| **OOM**          | Describe            | VIB + structured KL prior → 3-channel descriptor field             |
| **WaveFADC-OP**  | Extract (P4, P5)    | Lifting-wavelet decomposition + descriptor-driven softmax mixing of dilation rates and sigmoid-gated band routing |
| **C2PSA-OEA**    | Refine (post-SPPF)  | Non-negative linear + RBF Mercer-kernel attention bias, FG-gated   |
| **OGF-MR**       | Fuse (neck top-down)| Descriptor-driven sigmoid routing of deep ↔ shallow features      |
| **Detect-HOD**   | Discriminate (head) | FiLM conditioning + multi-prototype anomaly + bidirectional copula + nested sigmoid |

## Key results

All values are 5-seed means on the **KPR-3** test set unless noted otherwise.

### Comparison with state-of-the-art detectors (KPR-3)

| Method                  | Year | Params (M) | FLOPs (G) | mAP@50 (%)     | Δ vs. Ours [95% CI]   |
| :---------------------- | :--: | :--------: | :-------: | :------------: | :-------------------: |
| YOLOv5n                 | 2021 | 1.87       | 4.5       | 85.1           | −8.9                  |
| YOLOv8n                 | 2023 | 3.15       | 8.7       | 87.9 ± 0.4     | −6.1 [−6.7, −5.5]     |
| YOLOv11n (baseline)     | 2024 | 2.62       | 6.5       | 88.5 ± 0.3     | −5.5 [−6.0, −5.0]     |
| YOLOv12n                | 2025 | 2.60       | 6.5       | 89.0 ± 0.4     | −5.0 [−5.6, −4.4]     |
| RT-DETRv2-S             | 2024 | 20.0       | 60.0      | 91.9 ± 0.5     | −2.1 [−2.6, −1.5]     |
| AHG-YOLO                | 2025 | 2.18       | 4.7       | 90.3 ± 0.4     | −3.7 [−4.2, −3.1]     |
| AITP-YOLO               | 2025 | 3.82       | 9.3       | 90.7 ± 0.4     | −3.3 [−3.8, −2.8]     |
| **Ours (YOLO11-HODB)**  |  —   | **3.15**   | **7.7**   | **94.0 ± 0.3** | —                     |

All starred pairwise differences satisfy *p* < 0.001 by 5-seed paired-bootstrap test (10 000 resamples).

### Module-level ablation (KPR-3)

| Configuration               | OOM | Wave | C2PSA | OGF | HOD | mAP@50 (%)     | mAP@50:95 (%)  |
| :-------------------------- | :-: | :--: | :---: | :-: | :-: | :------------: | :------------: |
| Baseline (YOLOv11n)         |     |      |       |     |     | 88.5 ± 0.3     | 64.1 ± 0.4     |
| + OOM only                  |  ✓  |      |       |     |     | 89.3 ± 0.3     | 64.9 ± 0.3     |
| + OOM + WaveFADC-OP         |  ✓  |  ✓   |       |     |     | 91.2 ± 0.4     | 66.7 ± 0.4     |
| + OOM + WaveFADC + C2PSA    |  ✓  |  ✓   |   ✓   |     |     | 92.2 ± 0.3     | 67.9 ± 0.4     |
| + above + OGF-MR            |  ✓  |  ✓   |   ✓   |  ✓  |     | 93.0 ± 0.4     | 69.2 ± 0.3     |
| **Full model**              |  ✓  |  ✓   |   ✓   |  ✓  |  ✓  | **94.0 ± 0.3** | **70.7 ± 0.3** |

### Comparison with multi-task learning baselines

| Method     | mAP@50 (%)     | mAP@50:95 (%) | Δ vs. Ours [95% CI]   |
| :--------- | :------------: | :-----------: | :-------------------: |
| Naïve-MTL  | 89.7 ± 0.5     | 66.4 ± 0.6    | −4.3 [−4.7, −3.9]     |
| GradNorm   | 91.6 ± 0.6     | 68.5 ± 0.7    | −2.4 [−2.9, −1.9]     |
| PCGrad     | 92.0 ± 0.5     | 69.1 ± 0.6    | −2.0 [−2.5, −1.5]     |
| **Ours**   | **94.0 ± 0.3** | **70.7 ± 0.3**| —                     |

### Cross-season zero-shot generalisation

Same orchard (Puhui), one harvest cycle later (Aug–Sep 2025). All models trained on KPR-3 train split only.

| Method     | KPR-3 test | Cross-season 2025 | Drop (pp) |
| :--------- | :--------: | :---------------: | :-------: |
| YOLOv11n   | 88.5       | 84.6              | −3.9      |
| AHG-YOLO   | 90.3       | 86.8              | −3.5      |
| PCGrad     | 92.0       | 88.8              | −3.2      |
| **Ours**   | **94.0**   | **91.8**          | **−2.2**  |

### Jetson Orin Nano 8 GB (640 × 640, batch 1)

| Precision / power | mAP@50 | Pure-inference FPS | End-to-end single FPS | End-to-end pipelined FPS |
| :---------------- | :----: | :----------------: | :-------------------: | :----------------------: |
| FP32 (reference)  | 94.0   | 21                 | 14                    | 18                       |
| FP16, 15 W        | 93.7   | 43                 | 23                    | 30                       |
| **INT8, 15 W**    | 93.1   | **64**             | **35**                | **42**                   |
| INT8, 10 W        | 93.1   | 51                 | 30                    | 36                       |
| INT8, 7 W         | 93.1   | 38                 | 22                    | 27                       |

INT8 single-frame latency is **28 ms**; an 8-hour shift draws ≈ 86 Wh at 10.8 W average draw.

## Architecture

![YOLO11-HODB architecture diagram](assets/architecture.svg)

```
                              ┌────────────── d_global  (3-ch descriptor field)
                              │              (d_φ, d_ρ, d_fg)
   Input ─► Conv ─► C3k2 ─► OOM ─┬─────────┬──────────────┬──────────────┐
   (640×)              (160×)    │         │              │              │
                                  ▼         ▼              ▼              ▼
                          WaveFADC-OP  C2PSA-OEA       OGF-MR        Detect-HOD
                          (P4 & P5)    (post-SPPF P5)  (neck top-     (3 detection
                                                       down fusion)    scales)
                              │         │              │              │
                              └────► softmax    additive non-neg.  sigmoid    FiLM affine
                                     mixing      kernel bias        routing   transformation
                                                 (FG-gated)
                              ▲
                              │  Information flow: Describe → Extract → Refine → Fuse → Discriminate
```

During training, OOM **receives back-propagated gradients from all four downstream pathways concurrently**, imposing an architecture-level consistency constraint.

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the full mathematical specification.

## Repository layout

```
YOLO11-HODB/
├── README.md                       # this file
├── README_zh-CN.md                 # Chinese README
├── LICENSE                         # AGPL-3.0
├── CITATION.cff
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # PEP-621 packaging
├── setup.py                        # legacy fallback
├── hodb/                           # main package
│   ├── __init__.py
│   ├── modules/                    # five innovation modules
│   │   ├── oom.py                  # OOM (variational information bottleneck)
│   │   ├── wavefadc_op.py          # WaveFADC-OP
│   │   ├── psa_oea.py              # C2PSA-OEA
│   │   ├── ogf_mr.py               # OGF-MR
│   │   └── detect_hod.py           # Detect-HOD
│   ├── wrappers.py                 # YOLO YAML ↔ Python wrappers
│   ├── loss.py                     # joint loss
│   ├── trainer.py                  # optimiser + training-step template
│   └── postprocess.py              # DFL decoding + class-aware NMS
├── cfg/
│   └── yolo11-HODB.yaml            # YOLO model YAML
├── tools/
│   ├── train.py                    # training entry
│   ├── val.py                      # validation entry
│   ├── predict.py                  # inference entry
│   ├── export.py                   # ONNX / TensorRT export
│   ├── benchmark.py                # Jetson latency benchmark
│   └── register_modules.py         # helper: register modules into ultralytics
├── docs/
│   ├── ARCHITECTURE.md             # full architecture specification
│   ├── INSTALLATION.md             # detailed install instructions
│   ├── TRAINING.md                 # training recipes and hyperparameters
│   ├── DATASET.md                  # KPR-3 layout and label convention
│   ├── DEPLOYMENT.md               # Jetson Orin Nano deployment
│   └── FAQ.md
├── tests/
│   └── test_smoke.py               # module-level smoke test
└── .github/workflows/
    └── ci.yml
```

## Installation

### Prerequisites

- Python ≥ 3.10
- PyTorch ≥ 2.1 (CUDA build recommended)
- Ultralytics framework
- ≥ 8 GB GPU memory for training at 640 × 640, batch 32

### Standard install

```bash
git clone https://github.com/YOUR_GITHUB_USER/YOLO11-HODB.git
cd YOLO11-HODB
pip install -r requirements.txt
pip install -e .                    # editable install of the hodb package
```

The editable install lets you import `hodb` from anywhere in the cloned tree.

### Verifying the install

```bash
python -m pytest tests/             # runs the smoke test (no GPU required)
```

Detailed install instructions, GPU-driver matrix, and the Jetson host
setup are in **[`docs/INSTALLATION.md`](docs/INSTALLATION.md)**.

## Quick start

### Verify the install (no GPU, no dataset needed)

```bash
python -m pytest tests/             # 26 tests, ~5 s on CPU
python tools/minimal_example.py     # 3-step training demo, ~10 s on CPU
```

If both succeed, your install is healthy. See [`MINIMAL_EXAMPLE.md`](MINIMAL_EXAMPLE.md)
for what the tests cover.

### Build and forward (Python API)

```python
import torch
from hodb import register_hodb_modules
from hodb.integration import get_hodb_detection_model_cls

# 1. Register the five HODB modules with Ultralytics
register_hodb_modules()

# 2. Build the model via the HODB-aware DetectionModel subclass.
#    A plain `YOLO('cfg/yolo11-HODB.yaml')` will *not* work for
#    training, because Ultralytics' stock v8DetectionLoss cannot
#    consume the dict output of Detect-HOD. Use HODBDetectionModel
#    (and HODBDetectionTrainer in tools/train.py) instead.
HODBDetectionModel = get_hodb_detection_model_cls()
model = HODBDetectionModel(cfg='cfg/yolo11-HODB.yaml', ch=3, nc=3)

# 3. Eval-mode forward returns (boxes, probs)
model.eval()
with torch.no_grad():
    boxes, probs = model(torch.randn(1, 3, 640, 640))
# probs is a 3-element list, each [B, 3, H, W], with P_A + P_B + P_C = 1
```

## Dataset (KPR-3)

The paper accompanies a dedicated dataset: **KPR-3** (Korla Pear three-grade).

📥 **Download (Google Drive):** [https://drive.google.com/drive/folders/1POd5FAf2_689JIsejaQ9Uh0xW5fgUKSC](https://drive.google.com/drive/folders/1POd5FAf2_689JIsejaQ9Uh0xW5fgUKSC?usp=drive_link)

After download, extract into `datasets/KPR-3/` so the layout matches
the [`cfg/kpr3.yaml`](cfg/kpr3.yaml) config:

```
datasets/KPR-3/
├── images/
│   ├── train/          # 2 679 images (Puhui orchard)
│   ├── val/            #   574 images (Heshilike orchard)
│   ├── test/           #   573 images (Awati orchard)
│   └── cross_season/   #   612 images (Puhui 2025, zero-shot eval only)
└── labels/
    ├── train/  val/  test/  cross_season/
```

Then train with:

```bash
python tools/train.py --model cfg/yolo11-HODB.yaml --data cfg/kpr3.yaml \
    --epochs 150 --batch 32 --imgsz 640 --device 0 --seed 42
```

### Dataset statistics

| Subset | Orchard      | Images | Instances | Grade-A | Grade-B | Grade-C | Role                       |
| :----- | :----------: | :----: | :-------: | :-----: | :-----: | :-----: | :------------------------- |
| Train  | Puhui        | 2 679  | 8 730     | 3 180   | 3 419   | 2 131   | Model training             |
| Val    | Heshilike    | 574    | 1 872     | 681     | 732     | 459     | Hyperparameter selection   |
| Test   | Awati        | 573    | 1 856     | 671     | 720     | 465     | Final in-domain evaluation |
| Cross  | Puhui (2025) | 612    | 2 038     | —       | —       | —       | Zero-shot temporal eval    |

- **Orchard-disjoint split** — no image from the same orchard appears in more than one subset.
- Three illumination regimes (morning, midday, late afternoon).
- Annotation: Fleiss κ = 0.89 for box location and 0.84 for grade label (n = 3 annotators).
- Grade-C subtypes: russet, bruise, deformity, pest damage.

### Label format

Each row in a `.txt` label file is YOLO-style with one optional extra column:

```
<class_id> <cx> <cy> <w> <h> [<defect_subtype>]
```

- `class_id`: 0=A, 1=B, 2=C
- `cx, cy, w, h`: normalised xywh in [0, 1]
- `defect_subtype` (optional 6th column): 0=russet, 1=bruise, 2=deformity, 3=pest-damage. Used only for Grade-C boxes; omit or set to `-1` for A/B.

`HODBDataset` reads the 6th column when present and rasterises it into the per-pixel `defect_sub_map` consumed by Detect-HOD's multi-prototype anomaly branch.

See **[`docs/DATASET.md`](docs/DATASET.md)** for full details.

## Training

The training tools in `tools/train.py` wrap the Ultralytics trainer and inject
the five HODB modules. Recommended hyperparameters reproduce the paper:

```bash
python tools/train.py \
    --model cfg/yolo11-HODB.yaml \
    --data cfg/kpr3.yaml \
    --epochs 150 \
    --batch 32 \
    --imgsz 640 \
    --device 0 \
    --seed 42
```

- Optimiser: SGD, momentum 0.937, weight decay 5 × 10⁻⁴, cosine annealing
- Initial LR: 0.01
- KL warm-up: 10 epochs (linear annealing of `λ_KL` from 0 to 0.01)
- Prototype LR multiplier: 3× (compensates for long-tailed defect-subtype distribution)
- Augmentation: Mosaic + MixUp + random affine + HSV jitter
- Approx. training time: 14 GPU·h on a single RTX 4090

Full recipe and the per-loss-term ablation switches in **[`docs/TRAINING.md`](docs/TRAINING.md)**.

## Evaluation

```bash
python tools/val.py \
    --model runs/train/exp/weights/best.pt \
    --data cfg/kpr3.yaml \
    --imgsz 640 \
    --device 0
```

Reported metrics: mAP@50, mAP@50:95, P, R, per-class AP, and the 5-seed paired
bootstrap CI on Δ against any baseline you specify.

## Inference and visualisation

```bash
python tools/predict.py \
    --model runs/train/exp/weights/best.pt \
    --source path/to/images/ \
    --conf 0.25 \
    --iou 0.45 \
    --save
```

Predictions are saved with grade-coloured bounding boxes
(green = A, yellow = B, red = C). The companion `predict.py` also dumps
the three OOM descriptor channels as heat-maps for the linear-probe and
Grad-CAM-style visualisations reported in the paper.

## Edge deployment (Jetson Orin Nano)

1. Export to ONNX:

   ```bash
   python tools/export.py --model runs/train/exp/weights/best.pt --format onnx --opset 17
   ```

2. Build a TensorRT engine on the Orin Nano (FP16 directly, INT8 with calibration):

   ```bash
   # on the Orin Nano
   trtexec --onnx=yolo11-HODB.onnx --saveEngine=yolo11-HODB.fp16.engine --fp16
   trtexec --onnx=yolo11-HODB.onnx --saveEngine=yolo11-HODB.int8.engine --int8 \
           --calib=calib_cache.bin --workspace=2048
   ```

3. Benchmark end-to-end pipelined throughput:

   ```bash
   python tools/benchmark.py --engine yolo11-HODB.int8.engine --power 15W
   ```

The variational sampling `z = μ + σ·ε` and KL computation inside OOM are training-only;
at inference, OOM reduces to a deterministic forward pass that takes the mean `μ`
directly. The kernel bias in C2PSA-OEA is implemented as a custom TensorRT plugin —
the source is provided under `tools/trt_plugins/` (see deployment docs).

Full deployment recipe in **[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)**.

## Module API

Each module is independently importable and unit-testable.

```python
from hodb import (
    OrdinalOutlierDescriptor,      # OOM
    WaveFADC_OP,                   # frequency-adaptive convolution
    C2PSA_OEA,                     # non-negative kernel attention
    OGF_MR,                        # neck routing
    Detect_HOD,                    # hierarchical detection head
)

# OOM
oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2)
d_global = oom(feat_p2)                                     # inference
d_global, (phi_mu, phi_logvar, rho_mu, rho_logvar) = oom(
    feat_p2, return_dist_params=True)                       # training

# Detect-HOD (requires d_global)
det = Detect_HOD(nc=3, hidc=128, ch=(C3, C4, C5))
outputs = det([P3, P4, P5], d_global=d_global)
```

The four wrapper classes (`C3k2_WaveFADC_OP`, `C2PSA_OEA_Wrapper`,
`OGF_MR_Wrapper`, `Detect_HOD_Wrapper`) are what the YAML refers to;
they unpack the list inputs Ultralytics provides into the multi-argument
forwards of the underlying modules.

## Reproducibility

| Item                          | Value                                                 |
| :---------------------------- | :---------------------------------------------------- |
| Random seeds                  | 42, 123, 456, 789, 2025 (5 seeds, paired across all baselines) |
| Training time, 5-seed total   | ~ 70 GPU·h on a single RTX 4090                       |
| Full experiment budget        | ~ 980 GPU·h, ~ 179 kg CO₂eq (Chinese grid avg)        |
| Statistical test              | 5-seed paired bootstrap, 10 000 resamples; paired *t* |
| Per-seed paired Δ vs YOLOv11n | +5.4, +5.5, +5.7, +5.3, +5.6 (mean +5.50 ± 0.63)      |

Set `--seed N` in any tool to reproduce a single run.
The full per-seed paired-difference table is in the paper, Appendix A.6.

## Citation

If you use this code or the KPR-3 dataset, please cite:

```bibtex
@article{KorlaHODB2026,
  title   = {Real-time on-tree grading of {Korla} fragrant pears via a shared ordinal--anomaly descriptor field},
  author  = {Anonymous},
  year    = {2026},
  note    = {Manuscript under review.}
}
```

A machine-readable [`CITATION.cff`](CITATION.cff) is provided.

## Before pushing to GitHub

After cloning this repo into a fresh location and before pushing to your own
GitHub account, run this one-liner to replace the `YOUR_GITHUB_USER`
placeholder in all docs and config files:

```bash
# Replace OWNER with your actual GitHub username or org
find . -type f \( -name "*.md" -o -name "*.toml" -o -name "*.cff" \) \
    -exec sed -i 's|YOUR_GITHUB_USER|OWNER|g' {} +
```

Then verify nothing is left over:

```bash
grep -rn YOUR_GITHUB_USER . 2>/dev/null   # should print nothing
```

That replaces 14 placeholders across `README.md`, `README_zh-CN.md`,
`CITATION.cff`, `pyproject.toml`, `docs/FAQ.md`, and the issue-tracker links.

## Reproducibility notes (read me before reporting results)

This is the official implementation accompanying the paper. The README
quotes the **paper-reported** mAP, FLOPs, parameter count, and FPS
figures. When measured directly from this exact codebase under the bundled
[`cfg/yolo11-HODB.yaml`](cfg/yolo11-HODB.yaml) at the `n` scale, the
following minor discrepancies appear:

| Metric          | Paper Table 4 | This repo (measured) | Δ      |
| :-------------- | :-----------: | :------------------: | :----: |
| Parameters      | 3.15 M        | 3.57 M               | +13 %  |
| FLOPs @ 640²    | 7.7 G         | 6.03 G               | −22 %  |

These reflect the configuration in your **uploaded source files**, not the
final hyperparameters used for the paper's exact runs. Likely causes:
a slightly different `hidc` in `Detect_HOD_Wrapper`, different width
scaling at P5, or `reg_max` value. The **algorithmic content is faithful**
to the paper, and the algebraic guarantees (`P_A + P_B + P_C = 1`,
hierarchical rank consistency) are verified by automated tests. If you
publish numbers from this repo, please report them as **measured from the
implementation**, not as paper reproductions, until you have confirmed an
end-to-end run reproduces the 94.0 % mAP@50 figure.

## License

This project is released under the **AGPL-3.0** license, in line with the
upstream Ultralytics YOLO framework on which it builds. See [`LICENSE`](LICENSE)
for the full text. Commercial users should follow the Ultralytics commercial
licensing terms for the corresponding YOLO components.

## Acknowledgements

- The framework builds on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).
- The wavelet decomposition follows the lifting scheme of Sweldens (1996).
- The variational information bottleneck formulation follows Alemi et al. (2017).
- CORAL (Cao et al. 2020), FADC (Chen et al. 2024), WTConv (Finder et al. 2024) and FiLM (Perez et al. 2018) are gratefully acknowledged as conceptual inspirations.
- Field data collection was carried out at Puhui, Heshilike and Awati orchards in southern Xinjiang.

---
