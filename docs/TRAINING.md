# Training guide

This document describes how to reproduce the training recipe reported in the paper, and how to run the ablation variants.

## Table of contents

- [Quick reference recipe](#quick-reference-recipe)
- [Detailed hyperparameters](#detailed-hyperparameters)
- [Joint loss and its weights](#joint-loss-and-its-weights)
- [Discriminative learning rate for prototypes](#discriminative-learning-rate-for-prototypes)
- [KL annealing](#kl-annealing)
- [Five-seed evaluation protocol](#five-seed-evaluation-protocol)
- [Ablation switches](#ablation-switches)
- [Training resource budget](#training-resource-budget)
- [Troubleshooting](#troubleshooting)

## Quick reference recipe

The single command that reproduces the paper's primary configuration:

```bash
python tools/train.py \
    --model cfg/yolo11-HODB.yaml \
    --data cfg/kpr3.yaml \
    --epochs 150 \
    --batch 32 \
    --imgsz 640 \
    --device 0 \
    --seed 42 \
    --lr0 0.01 \
    --momentum 0.937 \
    --weight-decay 5e-4 \
    --name yolo11_hodb_seed42
```

To reproduce the full 5-seed evaluation, repeat with `--seed 42 | 123 | 456 | 789 | 2025` and average the resulting `runs/train/yolo11_hodb_seed*/results.csv` rows.

## Detailed hyperparameters

| Group              | Hyperparameter         | Value                              |
| :----------------- | :--------------------- | :--------------------------------- |
| **Optimiser**      | Type                   | SGD                                |
|                    | Initial learning rate  | 0.01                               |
|                    | Momentum               | 0.937                              |
|                    | Weight decay           | 5 × 10⁻⁴                           |
|                    | LR schedule            | Cosine annealing                   |
|                    | Prototype LR multiplier| 3 × (anomaly-branch prototypes)    |
| **Training**       | Epochs                 | 150                                |
|                    | Batch size             | 32                                 |
|                    | Input resolution       | 640 × 640                          |
|                    | Early-stop patience    | 50 epochs                          |
| **Augmentation**   | Mosaic                 | 1.0 (probability)                  |
|                    | MixUp                  | 0.15                               |
|                    | HSV-h                  | 0.015                              |
|                    | HSV-s                  | 0.7                                |
|                    | HSV-v                  | 0.4                                |
|                    | Random affine — translate | 0.1                              |
|                    | Random affine — scale  | 0.5                                |
|                    | Horizontal flip prob.  | 0.5                                |
| **OOM**            | φ_0 anchor             | 2.0                                |
|                    | ρ_0 anchor             | 3.0                                |
|                    | σ_p (prior std)        | 0.135 (log σ_prior = -1.0)         |
|                    | Initial logvar bias    | -2.0                               |
| **KL annealing**   | Warm-up T_w (epochs)   | 10                                 |
|                    | Target weight λ_KL*    | 0.01                               |
| **Detect-HOD**     | K (prototypes)         | 4                                  |
|                    | τ clamp range          | [0.1, 10.0]                        |
|                    | Coupling clamp         | γ ∈ [-0.5, 0.5] via 0.5·tanh       |
|                    | Anomaly BCE pos_weight | 3.0 (Grade-C upweight)             |
| **OGF-MR**         | Router target t_C / t_AB | 0.8 / 0.2                        |

These reproduce the paper's reported 94.0 ± 0.3 mAP@50 on the KPR-3 test set across five seeds.

## Joint loss and its weights

The total loss, summarised from [`ARCHITECTURE.md`](ARCHITECTURE.md):

```
L = L_box                                  (CIoU + DFL, handled by ultralytics)
  + L_ord                                  (BCE on A/B regions, with copula)
  + L_ano                                  (BCE on FG with C as positive, with copula)
  + λ_d   · L_defect                       (4-way CE on C-region subtypes)
  + λ_m   · L_manifold                     (OOM joint supervision, KL + focal)
  + λ_c   · L_cons                         (u_ord ↔ d_φ correlation)
  + λ_p   · L_probe                        (probe alignment, stop-grad on target)
  + λ_r   · L_route                        (router auxiliary BCE)
```

Recommended weights (from `hodb.compute_total_loss`):

| Weight        | Default value | Sensitivity                                         |
| :------------ | :-----------: | :-------------------------------------------------- |
| `λ_defect`    | 0.2           | < 0.5 pp on ± 50 % perturbation                     |
| `λ_manifold`  | 0.5           | Most sensitive; ± 50 % causes ≈ 1.0–1.5 pp swing    |
| `λ_cons`      | 0.1           | < 0.3 pp                                            |
| `λ_probe`     | 0.1           | < 0.3 pp                                            |
| `λ_route`     | 0.05          | < 0.4 pp                                            |
| `λ_KL*`       | 0.01          | Sensitive at extremes; too small → posterior collapse; too large → channel variance inflation |
| `λ_fg`        | 0.3           | < 0.4 pp                                            |

All weights lie inside performance plateaus on the validation set (see paper Appendix A.1, Table A1 for the full grid).

## Discriminative learning rate for prototypes

The four prototypes of Detect-HOD's anomaly branch represent the four Grade-C defect subtypes, which are **long-tailed**: pest damage is only ≈ 18 % of Grade-C instances. To compensate, prototypes are trained at 3 × the base learning rate via two parameter groups:

```python
from hodb import build_optimizer_with_prototype_lr

optimizer = build_optimizer_with_prototype_lr(
    model,
    base_lr=0.01,
    proto_lr_mult=3.0,
    momentum=0.937,
    weight_decay=5e-4,
)
```

If you wire the model through the Ultralytics trainer (which the `tools/train.py` script does), the trainer handles this internally — you do not need to call this function manually. It is exposed for custom training loops.

## KL annealing

To prevent posterior collapse in the variational information bottleneck, the KL term is linearly warmed up:

```
λ_KL(t) = min(1, t / T_w) · λ_KL*,    T_w = 10 epochs,    λ_KL* = 0.01
```

Setting `T_w = 0` (no warm-up) costs ≈ 0.7 pp mAP@50, consistent with the posterior-collapse risk noted in Section 3.2.1 of the paper. Setting `T_w > 20` slows convergence without improving final accuracy.

The annealing coefficient is passed into `compute_total_loss(..., kl_anneal=min(1, epoch / T_w))` per step; the `tools/train.py` script does this automatically.

## Five-seed evaluation protocol

The paper reports 5-seed means ± SD with paired-bootstrap 95 % CIs on Δ against each baseline. To reproduce:

```bash
# Five-seed loop (Bash)
for seed in 42 123 456 789 2025; do
    python tools/train.py \
        --model cfg/yolo11-HODB.yaml --data cfg/kpr3.yaml \
        --epochs 150 --batch 32 --imgsz 640 --device 0 \
        --seed $seed --name "ours_seed_${seed}"
done

# Validate each
for seed in 42 123 456 789 2025; do
    python tools/val.py \
        --model "runs/train/ours_seed_${seed}/weights/best.pt" \
        --data cfg/kpr3.yaml --split test \
        --name "ours_seed_${seed}_test"
done
```

Then average across seeds and run a paired bootstrap on the per-seed differences vs. any baseline. The baseline runs must use the **same** five seeds for a valid paired comparison.

### Per-seed paired difference vs. YOLOv11n (paper)

| Baseline   | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 2025 | Mean Δ ± SD       |
| :--------- | :-----: | :------: | :------: | :------: | :-------: | :---------------: |
| YOLOv11n   | +5.4    | +5.5     | +5.7     | +5.3     | +5.6      | **+5.50 ± 0.63**  |
| YOLOv8n    | +6.0    | +5.8     | +6.7     | +5.9     | +6.1      | +6.10 ± 0.71      |
| YOLOv12n   | +5.0    | +5.1     | +5.3     | +4.6     | +5.0      | +5.00 ± 0.76      |
| AHG-YOLO   | +3.7    | +3.5     | +4.0     | +3.6     | +3.7      | +3.70 ± 0.69      |
| RT-DETRv2-S| +2.0    | +2.4     | +1.7     | +2.3     | +2.1      | +2.10 ± 0.44      |

All paired *t* tests give *p* < 0.001 with 95 % CIs that exclude zero.

## Ablation switches

The joint loss exposes a `disable` set for module-level ablation experiments:

```python
from hodb import compute_total_loss

# Example: ablate the OOM supervision (B0 configuration in paper Table 3)
loss = compute_total_loss(
    outputs, d_global, gt, strides,
    disable={"manifold"}
)

# Available switches:
#   "ord"      -- disable ordinal BCE
#   "ano"      -- disable anomaly BCE
#   "defect"   -- disable defect-subtype CE
#   "manifold" -- disable OOM joint supervision (KL + focal)
#   "cons"     -- disable u_ord <-> d_phi consistency
#   "probe"    -- disable probe alignment
#   "route"    -- disable router auxiliary BCE
```

For module-level ablation (turning off WaveFADC-OP, C2PSA-OEA, OGF-MR or Detect-HOD), use a modified YAML configuration. The paper's Table 3 reports a full ablation grid; here is the mapping:

| Config | YAML changes from `cfg/yolo11-HODB.yaml`                                  |
| :----- | :------------------------------------------------------------------------ |
| A0     | All HODB modules replaced by standard YOLOv11n equivalents (the baseline) |
| B0     | Keep only `OrdinalOutlierDescriptor` (OOM); the four wrappers reverted    |
| A1     | OOM + `C3k2_WaveFADC_OP` only                                             |
| A2     | OOM + `C2PSA_OEA_Wrapper` only                                            |
| A3     | OOM + `OGF_MR_Wrapper` only                                               |
| A4     | OOM + `Detect_HOD_Wrapper` only                                           |
| B2     | OOM + WaveFADC + C2PSA                                                    |
| B3     | OOM + WaveFADC + C2PSA + OGF                                              |
| **B4** | **Full model — `cfg/yolo11-HODB.yaml` unchanged**                         |

We do not bundle eight separate YAML files; the canonical YAML is annotated so individual modules are easy to toggle. See `cfg/yolo11-HODB.yaml`, lines 75, 84, 91, 103, 111 and 128 — each corresponds to one wrapper insertion point.

## Training resource budget

| Cost item                            | Single seed       | Five seeds          |
| :----------------------------------- | :---------------: | :-----------------: |
| Wall-clock on RTX 4090, 24 GB        | ~ 14 h            | ~ 70 h              |
| Peak GPU memory                      | ~ 18 GB           | —                   |
| Energy consumption (320 W avg)       | ~ 4.5 kWh         | ~ 22.4 kWh          |
| Carbon footprint (Chinese grid avg)  | ~ 2.5 kg CO₂eq    | ~ 12.7 kg CO₂eq     |

The 14 mainstream-detector baselines reported in Table 4 add ≈ 840 GPU·h, and the ablation / cross-dataset experiments another ≈ 70 GPU·h, bringing the **total paper budget to ≈ 980 GPU·h, ≈ 179 kg CO₂eq**.

## Troubleshooting

### Training accuracy plateaus below 90 % around epoch 30

If your KPR-3 split is correct and the baseline YOLOv11n reaches ≈ 88 %, check that:

1. `register_hodb_modules()` ran before model construction (otherwise the model silently falls back to standard YOLO components and the OOM descriptor field is not generated).
2. The KL annealing is active — `kl_anneal` should be reaching 1.0 around epoch 10 and the OOM dist params should differ noticeably from the prior `N(0, 1)`.
3. The auxiliary probe / routing losses are being aggregated — `outputs["probe_losses"]` and `outputs["route_aux_losses"]` should be non-empty during training.

### Loss spikes after `epoch=10`

The KL term becomes fully active at epoch 10. If the loss spikes by > 50 % at that boundary, the structured-KL anchors `(φ_0, ρ_0)` are probably too aggressive for your dataset. Try `φ_0 = 1.5, ρ_0 = 2.5` (the conservative end of the admissible range) before tuning further.

### Coupling coefficients diverge to ± 0.5

By design the coefficients are clamped to `[-0.5, 0.5]` via `0.5 · tanh(·)`. If they saturate at the bounds across all seeds, the supervision signals are not separable enough — verify the foreground / `¬C` masking inside the BCE losses is correctly computed.

### Out-of-memory at batch 32

The full HODB model has ≈ 3.15 M parameters and ≈ 7.7 GFLOPs at 640 × 640 — comparable to YOLOv11n. If you OOM at batch 32, the chief culprit is usually mixed-precision being off; enable AMP via the Ultralytics trainer (`amp=True`).

---

For further questions, please consult [`docs/FAQ.md`](FAQ.md) or open a [GitHub issue](https://github.com/YOUR_GITHUB_USER/YOLO11-HODB/issues).
