# HODB

**Real-time on-tree Korla pear grading with a shared ordinal–anomaly descriptor field**

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange)](https://pytorch.org/)
[![KPR-3 mAP@50](https://img.shields.io/badge/KPR--3%20mAP%4050-94.0-green)]()

Official implementation accompanying the manuscript *“Real-time on-tree Korla
pear grading with a shared ordinal–anomaly descriptor field”*.

## Overview

On-tree Korla pear grading combines two decisions with different visual
structure: the gradual appearance transition between Grades A and B, and the
surface-defect boundary separating Grade C from non-C fruit. HODB makes these
two kinds of evidence explicit through a shallow three-channel
ordinal–anomaly descriptor field:

- `d_phi`: ordinal A/B tendency;
- `d_rho`: Grade-C anomaly tendency;
- `d_fg`: foreground confidence.

The same field conditions four later stages through operators matched to their
roles: softmax mixing in WaveFADC-OP, a kernel bias with non-negative
learnable weights in C2PSA-OEA,
sigmoid routing in OGF-MR, and FiLM modulation in Detect-HOD. The hierarchical
head first resolves C versus non-C and then A versus B within the non-C branch.
Its three output probabilities sum to one by construction.

![HODB architecture](assets/architecture.svg)

## Paper-reported results

All KPR-3 accuracy values below are mean ± SD over seeds 42, 123, 456, 789 and
2025. Scratch and COCO-pretrained runs are reported separately.

| Method | Scratch mAP@50 | Scratch mAP@50:95 | Pretrained mAP@50 | Pretrained mAP@50:95 | Params | FLOPs |
| :-- | --: | --: | --: | --: | --: | --: |
| YOLOv11n | 88.6 ± 0.3 | 64.1 ± 0.4 | 90.7 ± 0.3 | 66.8 ± 0.3 | 2.62 M | 6.50 G |
| **HODB** | **94.0 ± 0.3** | **70.7 ± 0.3** | **94.5 ± 0.2** | **71.4 ± 0.3** | **3.15 M** | **7.70 G** |

Under scratch training, HODB improves on YOLOv11n by 5.4 mAP@50 points and
6.6 mAP@50:95 points.

Matched-instance and robot-facing results:

| Metric | YOLOv11n | HODB |
| :-- | --: | --: |
| Three-grade accuracy | 86.8 ± 0.5 | **92.6 ± 0.4** |
| A/B ordinal accuracy | 89.1 ± 0.5 | **94.8 ± 0.4** |
| C-versus-non-C F1 | 89.7 ± 0.4 | **94.2 ± 0.3** |
| Unsafe-pick rate | 4.8 ± 0.3 | **2.1 ± 0.2** |

Jetson Orin Nano 8 GB deployment results at batch size 1:

| Precision / power mode | mAP@50 | Pure inference | Serial end-to-end | Pipelined throughput |
| :-- | --: | --: | --: | --: |
| FP32 | 94.0 | 47.6 ms | 67.6 ms / 14.8 FPS | 18 FPS |
| FP16, 15 W | 93.7 | 23.3 ms | 43.3 ms / 23.1 FPS | 30 FPS |
| **INT8, 15 W** | **93.1** | **15.6 ms** | **35.6 ms / 28.1 FPS** | **42 FPS** |
| INT8, custom 10 W | 93.1 | 19.6 ms | 39.6 ms / 25.3 FPS | 36 FPS |
| INT8, 7 W | 93.1 | 26.3 ms | 46.3 ms / 21.6 FPS | 27 FPS |

The 42 FPS value is steady-state pipelined throughput; it is not the reciprocal
of the serial end-to-end latency. Pure-inference latency is GPU forward time.
Serial latency includes capture (12 ms), preprocessing (3 ms), inference,
postprocessing (4 ms) and I/O (1 ms). For INT8 at 15 W, 42 pipelined FPS
corresponds to a 23.8 ms inter-frame completion interval, while the serial
latency of one frame is 35.6 ms. The measured INT8 power draw was 10.8 W,
equivalent to approximately 86 Wh over an eight-hour continuous workday.

### Deployment-domain camera transfer

The robot-camera set contains 436 images and 1,421 instances and is not used
for training or model selection. Entries are descriptive averages over the
same five trained checkpoints used in the main experiments.

| Method | Test domain | mAP@50 | Grade accuracy | Pick/reject accuracy |
| :-- | :-- | --: | --: | --: |
| YOLOv11n | Smartphone KPR-3 | 88.6 | 86.8 | 91.9 |
| YOLOv11n | Robot camera, zero shot | 84.1 | 82.7 | 88.4 |
| HODB | Smartphone KPR-3 | 94.0 | 92.6 | 96.3 |
| HODB | Robot camera, zero shot | 90.9 | 89.8 | 93.7 |
| HODB | Robot camera, colour calibrated | 92.2 | 91.1 | 94.8 |

### Same-orchard temporal evaluation

| Method | KPR-3 test mAP@50 | Puhui 2025 mAP@50 | Difference | 95% CI |
| :-- | --: | --: | --: | --: |
| YOLOv11n | 88.6 ± 0.3 | 84.6 ± 0.6 | −4.0 | −4.5 to −3.5 |
| AHG-YOLO | 90.3 ± 0.4 | 86.8 ± 0.5 | −3.5 | −4.0 to −3.0 |
| PCGrad | 92.0 ± 0.5 | 88.8 ± 0.5 | −3.2 | −3.6 to −2.7 |
| HODB | 94.0 ± 0.3 | 91.8 ± 0.4 | −2.2 | −2.6 to −1.8 |

The difference is Puhui 2025 minus the Awati 2024 KPR-3 test result and
therefore combines orchard and temporal changes; it is not interpreted as a
pure seasonal effect.

## Repository layout

```text
HODB/
├── README.md
├── CITATION.cff
├── cfg/
│   ├── kpr3.yaml
│   └── yolo11-HODB.yaml
├── hodb/
│   ├── integration/
│   ├── modules/
│   ├── loss.py
│   ├── postprocess.py
│   ├── trainer.py
│   └── wrappers.py
├── tools/
│   ├── train.py
│   ├── val.py
│   ├── predict.py
│   ├── export.py
│   ├── benchmark.py
│   └── sam_mask_audit.py
├── docs/
└── tests/
```

## Installation

```bash
git clone https://github.com/DynaVLA/HODB.git
cd HODB
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest tests/
```

See [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for workstation and Jetson
environment notes.

## Dataset

KPR-3 contains 3,826 images and 12,458 annotated fruit instances from three
commercial orchards. The train, validation and test partitions are
orchard-disjoint.

[Download KPR-3 from Google Drive](https://drive.google.com/drive/folders/1POd5FAf2_689JIsejaQ9Uh0xW5fgUKSC?usp=drive_link)

Expected layout:

```text
datasets/KPR-3/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each YOLO label row may include an optional Grade-C subtype:

```text
<class_id> <cx> <cy> <w> <h> [<defect_subtype>]
```

Top-level classes are `0=A`, `1=B`, `2=C`. Grade-C subtype IDs are
`0=russet`, `1=bruise`, `2=deformity`, and `3=pest damage`. The dataset loader
keeps subtype labels aligned through Mosaic, MixUp and affine transforms before
constructing the dense supervision map. Full details are in
[`docs/DATASET.md`](docs/DATASET.md).

### SAM mask condition in the foreground-label audit

The SAM condition uses the official Segment Anything implementation with the
ViT-H checkpoint `sam_vit_h_4b8939.pth`. Each annotated fruit bounding box is
supplied as the sole box prompt with `multimask_output=True`. Of the three
candidate masks, the mask with the highest SAM-predicted mask-quality score is
selected, clipped to the annotated box and binarised at the default zero-logit
threshold.

No point prompt, grade label, morphological or edge refinement, manual
correction, or fallback to an ellipse or box mask is used. Empty or degenerate
outputs remain empty for metric computation. The resulting masks are used
unchanged for the mask-quality audit and the controlled foreground-label
comparison.

The corresponding entry point is
[`tools/sam_mask_audit.py`](tools/sam_mask_audit.py):

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
python tools/sam_mask_audit.py \
  --image-dir datasets/KPR-3/images/audit \
  --label-dir datasets/KPR-3/labels/audit \
  --output-dir runs/sam_mask_audit \
  --checkpoint sam_vit_h_4b8939.pth \
  --device cuda
```

## Training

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

Experiments use Python 3.10, PyTorch 2.1 and the Ultralytics framework on one
NVIDIA RTX 4090. The reference protocol uses SGD with initial learning rate
0.01, momentum 0.937, weight decay `5e-4`, a ten-epoch linear warm-up of
`lambda_KL` to 0.01, and a 3× learning-rate multiplier for the four defect
prototypes. Training uses 150 epochs, 640 × 640 input, batch size 32, cosine
annealing, Mosaic, MixUp, random affine transforms and HSV colour jittering.
The loss keeps prototype-manifold, structured-KL and foreground terms
separate.

Repeat the same protocol with seeds `42`, `123`, `456`, `789` and `2025` for
the five-seed evaluation.

See [`docs/TRAINING.md`](docs/TRAINING.md) for loss definitions and the
evaluation protocol.

### Compute cost

Training the full model for 150 epochs on one RTX 4090 takes 14 GPU·h. The
complete scratch and pretrained comparisons, controlled ablations and
cross-orchard evaluations required 1,684 GPU·h. Using a measured mean board
power of 320 W and a carbon intensity of 0.5703 kg CO2e/kWh gives an estimated
compute-related footprint of 307 kg CO2e.

## Evaluation

```bash
python tools/val.py \
  --model runs/train/exp/weights/best.pt \
  --data cfg/kpr3.yaml \
  --imgsz 640 \
  --device 0
```

Paired comparisons require the same five seeds for each method. The paper uses
10,000 paired-bootstrap resamples for percentile 95% confidence intervals and
two-sided paired t-tests with Holm adjustment across the 14 baselines,
separately within each training-regime–metric family. These seed-level
analyses describe training stochasticity rather than population-level
variation across orchards, years or devices.

## Inference

```bash
python tools/predict.py \
  --model runs/train/exp/weights/best.pt \
  --source path/to/images \
  --conf 0.25 \
  --iou 0.45 \
  --save
```

## Deployment

```bash
python tools/export.py \
  --model runs/train/exp/weights/best.pt \
  --format onnx \
  --opset 17

python tools/benchmark.py \
  --engine yolo11-HODB.int8.engine \
  --imgsz 640 \
  --warmup 100 \
  --iters 500
```

`tools/benchmark.py` measures pure inference. See
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for the complete deployment
protocol.

## Method references

- Lin et al. (2017), [*Focal Loss for Dense Object
  Detection*](https://doi.org/10.1109/ICCV.2017.324), ICCV.
- Li et al. (2020), [*Generalized Focal Loss: Learning Qualified and
  Distributed Bounding Boxes for Dense Object
  Detection*](https://proceedings.neurips.cc/paper/2020/hash/f0bda020d2470f2e74990a07a607ebd9-Abstract.html),
  NeurIPS.
- Zheng et al. (2020), [*Distance-IoU Loss: Faster and Better Learning for
  Bounding Box Regression*](https://doi.org/10.1609/aaai.v34i07.6999), AAAI.
- Kirillov et al. (2023), [*Segment
  Anything*](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html),
  ICCV.
- Chattopadhay et al. (2018), [*Grad-CAM++: Generalized Gradient-Based Visual
  Explanations for Deep Convolutional
  Networks*](https://doi.org/10.1109/WACV.2018.00097), WACV.

## Citation

```bibtex
@article{KorlaHODB2026,
  title  = {Real-time on-tree {Korla} pear grading with a shared ordinal--anomaly descriptor field},
  author = {Cao, Bingyu and Zhou, Peng and Yang, Zhikai and Chen, Wei and Wang, Yingchao and Kan, Mingqi and Chen, Haiyong},
  year   = {2026}
}
```

A machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

## License

This repository is released under the AGPL-3.0 license. See [`LICENSE`](LICENSE).
Users of the upstream Ultralytics framework must also comply with its
applicable licensing terms.
