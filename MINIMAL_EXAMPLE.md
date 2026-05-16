# Minimal example — verify the pipeline without KPR-3

This document shows how to confirm YOLO11-HODB is working end-to-end
**before** you download the KPR-3 dataset. Useful as:

- A reviewer's quick sanity check (no dataset needed)
- A regression test after refactoring
- A way to debug install issues without waiting on a real training run

## Prerequisites

You only need PyTorch and Ultralytics installed. No GPU required.

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick smoke test (5 seconds, CPU)

```bash
python -m pytest tests/
```

Expected output:

```
========================= 26 passed in 5.04s =========================
```

The 26 tests cover:

- **Package imports** — all 26 public symbols of `hodb` resolve
- **Module forward passes** — every innovation module forwards on dummy inputs
- **Algebraic guarantees** —
  - `P_A + P_B + P_C = 1` under random coupling coefficients
  - hierarchical rank consistency `P(y≤A) ≤ P(y≤B) ≤ P(y≤C)`
- **YOLO wrappers** — all four wrappers unpack list inputs correctly
- **Integration** — `HODBDetectionModel` builds from YAML, runs train/eval forward, computes 6-component loss, backward propagates into all 5 innovation modules

If any of these fail, the issue is in the install or the package itself,
**not** in your data.

## End-to-end training loop (10 seconds, CPU)

```bash
python tools/minimal_example.py
```

This script:

1. Builds the full YOLO11-HODB-n model from `cfg/yolo11-HODB.yaml`
2. Runs three optimisation steps with synthetic random images and boxes
3. Prints all 6 loss components per step
4. Asserts `P_A + P_B + P_C = 1` at every detection scale

Expected output (your numbers will differ — random seed):

```
======================================================================
YOLO11-HODB minimal example
======================================================================
Model built. 3.57 M parameters, strides = [8.0, 16.0, 32.0]

Running three training steps...
  step       box       dfl       ord       ano    defect  hodb_aux     total
     0    1.5050    4.4628    0.8867    1.1346    0.2778    5.9658     28.47
     1    1.4120    4.2101    0.7675    0.9589    0.0000    6.0964     26.89
     2    1.9837    4.1750    0.7651    0.9900    0.0000    0.5929     17.01

======================================================================
Done. All loss components are finite and gradient flow is active.
For a real training run, see `tools/train.py` and the
KPR-3 dataset link in the README.
======================================================================
```

The total should decrease over the three steps — the model is over-fitting
to two random boxes, which is the healthy signal.

## What this proves

If both the pytest suite and the minimal example pass, you have verified:

- ✓ All 5 innovation modules instantiate and forward correctly
- ✓ The YAML parses through `hodb_parse_model`
- ✓ Model builds with correct strides `[8, 16, 32]`
- ✓ Training-mode forward returns the 10-key dict expected by `HODBLoss`
- ✓ Eval-mode forward returns `(boxes, probs)` with normalised probabilities
- ✓ `HODBLoss` computes all 6 components in the documented order
- ✓ Backward propagates gradients into every innovation module
- ✓ KL annealing coefficient is settable
- ✓ `HODBDataset` rasterises `defect_sub_map` from the optional 6th-column subtype labels

The **only** ingredient left for paper-level results is the KPR-3 dataset —
download from the link in the [README](README.md#dataset-kpr-3) and run
`python tools/train.py --data cfg/kpr3.yaml --seed 42`.

## When this script is not enough

This minimal example does **not** verify:

- Actual mAP performance on real data (no labels of meaningful semantics)
- DataLoader speed under augmentation pipelines
- Multi-GPU / DDP training
- TensorRT export and INT8 calibration

For those you need a real training run; see [docs/TRAINING.md](docs/TRAINING.md)
and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).
