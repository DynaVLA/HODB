# Training guide

This guide documents the final manuscript protocol and the corresponding
training interfaces in this repository.

## Reference command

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
  --kl-warmup-epochs 10 \
  --prototype-lr-mult 3.0 \
  --name hodb_seed42
```

## Hyperparameters

| Group | Hyperparameter | Value |
| :-- | :-- | --: |
| Optimiser | SGD initial learning rate | 0.01 |
|  | Momentum | 0.937 |
|  | Weight decay | `5e-4` |
|  | Schedule | Cosine annealing |
|  | Defect-prototype LR multiplier | 3× |
| Training | Epochs | 150 |
|  | Batch size | 32 |
|  | Input resolution | 640 × 640 |
| OOM | `phi_0` | 2.0 |
|  | `rho_0` | 3.0 |
|  | Prior standard deviation `sigma_p` | 0.135 |
|  | Initial posterior log-variance bias | -2.0 |
| KL | Warm-up | 10 epochs |
|  | Target weight | 0.01 |
| Detect-HOD | Defect prototypes | 4 |
|  | Temperature range | [0.1, 10.0] |
|  | Coupling range | [-0.5, 0.5] |
| OGF-MR | Route targets for C / A-B | 0.8 / 0.2 |

The prior variance is `sigma_p²`; therefore the corresponding log-variance is
`2 log(0.135)`. It must not be confused with the posterior head's initial
log-variance bias of -2.0.

## Joint loss

The implementation keeps the loss terms separate:

```text
L = L_box
  + L_ord
  + L_ano
  + lambda_defect   L_defect
  + lambda_manifold L_manifold
  + lambda_cons     L_cons
  + lambda_probe    L_probe
  + lambda_route    L_route
  + anneal(t) lambda_KL L_KL
  + lambda_fg       L_fg
```

- `L_box` contains CIoU and Distribution Focal Loss terms from the detector.
- `L_ord` supervises A/B evidence on non-C fruit.
- `L_ano` supervises C-versus-non-C evidence on foreground fruit.
- `L_defect` is the four-subtype cross-entropy term.
- `L_manifold` separates defect prototypes and aligns them with subtype
  features.
- `L_cons` aligns the ordinal direction with the descriptor field.
- `L_probe` trains the OGF-MR auxiliary probes.
- `L_route` supervises OGF-MR route logits on the foreground.
- `L_KL` applies the class-structured OOM prior.
- `L_fg` is the foreground Focal Loss.

Default auxiliary weights:

| Weight | Value |
| :-- | --: |
| `lambda_defect` | 0.2 |
| `lambda_manifold` | 0.5 |
| `lambda_cons` | 0.1 |
| `lambda_probe` | 0.1 |
| `lambda_route` | 0.05 |
| `lambda_KL` | 0.01 after warm-up |
| `lambda_fg` | 1.0 |

The KL schedule is

```text
anneal(t) = min(1, t / 10).
```

## Prototype optimiser group

The four defect prototypes are assigned to a separate SGD parameter group with
three times the base learning rate. `HODBDetectionTrainer.build_optimizer()`
constructs this group automatically. The trainer removes HODB-only options
from the Ultralytics override dictionary before calling the upstream trainer,
so `--kl-warmup-epochs` and `--prototype-lr-mult` are not treated as unknown
Ultralytics settings.

For a custom loop:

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

## Five-seed protocol

Use the same seed set for every method:

```bash
for seed in 42 123 456 789 2025; do
  python tools/train.py \
    --model cfg/yolo11-HODB.yaml \
    --data cfg/kpr3.yaml \
    --epochs 150 \
    --batch 32 \
    --imgsz 640 \
    --device 0 \
    --seed "${seed}" \
    --name "hodb_seed_${seed}"
done
```

The paper reports mean ± SD over the five seeds. Pairwise method comparisons
use the per-seed paired differences, 10,000 paired-bootstrap resamples, paired
t-tests and Holm correction over the baseline family.

## Dataset augmentation and subtype labels

KPR-3 label rows may contain a sixth column for Grade-C subtype. The dataset
loader temporarily encodes the four subtypes as distinct transform-time class
IDs so that Mosaic, MixUp and affine transforms keep subtype identity attached
to the correct box. During collation, those temporary IDs are decoded back to
top-level class C plus a separate subtype map.

Do not rasterise subtype maps before geometric augmentation: doing so can
detach a subtype from its transformed box.

## Resource accounting

The final manuscript reports a total experimental budget of **1,684 GPU·h**.
Using the stated 0.320 kW average power and 0.5703 kg CO2e/kWh grid factor gives
approximately **307 kg CO2e**.

These figures cover the complete study rather than one training run.

## Verification

```bash
python -m pytest tests/
python -m compileall hodb tools tests
```

Then verify:

1. all prototype parameters appear in the 3× learning-rate group;
2. `route_logits` and `prototypes` are present in training outputs;
3. KL weight reaches 0.01 after epoch 10;
4. transformed Grade-C boxes retain the correct subtype.
