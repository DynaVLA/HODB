# Architecture specification

This document provides the full mathematical and structural specification of YOLO11-HODB. It is the technical companion to the high-level overview in the [main README](../README.md).

## Table of contents

- [Design rationale: shared conditional field](#design-rationale-shared-conditional-field)
- [Information flow](#information-flow)
- [Notation](#notation)
- [Module 1 — OOM (Ordinal–Anomaly Module)](#module-1--oom-ordinalanomaly-module)
- [Module 2 — WaveFADC-OP](#module-2--wavefadc-op)
- [Module 3 — C2PSA-OEA](#module-3--c2psa-oea)
- [Module 4 — OGF-MR](#module-4--ogf-mr)
- [Module 5 — Detect-HOD](#module-5--detect-hod)
- [Joint loss](#joint-loss)
- [Algebraic properties of the head](#algebraic-properties-of-the-head)

## Design rationale: shared conditional field

The two grading decisions place fundamentally different demands on the feature representation:

- **Ordinal A/B discrimination** relies on mid- to low-frequency semantics — fruit-shape integrity and colour consistency.
- **Grade-C anomaly detection** relies on high-frequency textures localised at defects.

A single discrimination head cannot accommodate both, and forcing them through one feature channel trades parameters between conflicting demands. Instead of sharing features, we share the *prior*. The tendency of a pixel to belong to Grade A or to Grade C is more fundamental than the discrete decision: it is invariant to the choice of discrimination head. Once this prior is made explicit at a shallow stage and broadcast downstream, the network gains an architecture-level consistency constraint without committing to any unified discrimination form.

This is **Strategy B (shared conditional field)** in contrast to **Strategy A (per-layer adaptation)**. Empirically, multi-task learning baselines that act on task conflict only at the loss (GradNorm) or gradient (PCGrad) level fall 2.0–2.4 mAP@50 points short of this design on KPR-3.

## Information flow

The network organises itself as a **five-stage unidirectional flow**:

```
Describe → Extract → Refine → Fuse → Discriminate
   OOM    WaveFADC  C2PSA   OGF-MR  Detect-HOD
           -OP      -OEA
```

OOM, the sole descriptor generator, sits at the Describe stage (a shallow backbone position, P2 / stride 4). Its three-channel output

```
d_global = (d_φ, d_ρ, d_fg)
```

is broadcast to every downstream scale by bilinear interpolation. The four adapter modules are placed one per remaining stage:

| Module        | Stage         | Location                  | Consumption form                          | Main channels      |
| :------------ | :------------ | :------------------------ | :---------------------------------------- | :----------------- |
| WaveFADC-OP   | Extract       | Backbone P4 and P5        | Logit input to softmax mixing of dilations and band routing | d_ρ, |d_φ|       |
| C2PSA-OEA     | Refine        | Post-SPPF P5              | Additive non-negative Mercer-kernel bias  | d_φ, d_ρ, d_fg     |
| OGF-MR        | Fuse          | Neck top-down pathway     | Sigmoid routing weights (deep ↔ shallow) | d_φ, d_ρ           |
| Detect-HOD    | Discriminate  | Three detection scales    | FiLM conditioning of classification feat. | d_φ, d_ρ           |

During training, OOM **receives back-propagated gradients from all four pathways concurrently**, so the update direction of `d` is driven by a weighted combination of four loss gradients — an architecture-level consistency constraint that no MTL gradient surgery imposes.

### Operator–location matching principles

The four consumption forms are not interchangeable. The assignment follows four functional principles:

1. **Discrete selection among mutually exclusive candidates** → softmax mixing  
   *Used by WaveFADC-OP* to mix candidate dilation rates.

2. **Correction of an existing quantity, main structure preserved** → additive bias with non-negative learnable kernel weights  
   *Used by C2PSA-OEA* to superpose a descriptor-driven bias on standard attention scores.

3. **Spatially adaptive weight allocation among parallel pathways** → sigmoid routing  
   *Used by OGF-MR* for deep / shallow fusion weights.

4. **Global conditional modulation of a high-dimensional feature, identity at init** → FiLM affine transformation  
   *Used by Detect-HOD* to inject the shallow prior into the deep classification feature.

This principle generalises beyond pears: any network with a shared prior field should choose its downstream operator by functional role, not by surface familiarity.

## Notation

| Symbol                       | Meaning                                                              |
| :--------------------------- | :------------------------------------------------------------------- |
| `d = (d_φ, d_ρ, d_fg)`       | Descriptor field, 3 channels                                         |
| `d_φ ∈ tanh(·) ∈ [-1, 1]`    | Ordinal channel (A vs. B tendency)                                  |
| `d_ρ ∈ σ_s(·) ∈ [0, 1]`     | Anomaly channel (C tendency)                                        |
| `d_fg ∈ σ_s(·) ∈ [0, 1]`    | Foreground confidence                                                |
| `μ, log σ²`                  | Variational distribution parameters per channel                      |
| `±φ_0, ±ρ_0`                 | Structured-KL anchor magnitudes in logit space (paper: 2.0, 3.0)     |
| `σ_p`                        | Latent-space standard deviation of the prior (paper: 0.135)          |
| `L ∈ {-1, 0, 1, 2}^{H × W}`  | Pixel-level label map: background, A, B, C                           |
| `γ_{a→o}, γ_{o→a}`           | Detect-HOD cross-branch coupling coefficients ∈ [-0.5, 0.5]         |
| `P_A, P_B, P_C`              | Final grade probabilities (sum exactly to 1)                         |
| `η_base, o_base`             | Pre-coupling anomaly / ordinal logits in Detect-HOD                  |
| `η_final, o_final`           | Post-coupling logits feeding the nested sigmoid                      |

## Module 1 — OOM (Ordinal–Anomaly Module)

### Trunk

A cascade of 1 × 1 → 3 × 3 → 3 × 3-dilated-2 convolutions with GroupNorm and SiLU. Effective receptive field 7 × 7 in feature-map coordinates, i.e. ≈ 28 × 28 in image coordinates at the P2 deployment site under a 640 × 640 input.

This value must:

- *exceed* the characteristic skin-texture scale of a single fruit, so shape contour and colour transitions are captured;
- *stay below* the extent of a single fruit, so cross-instance aliasing is avoided.

### Variational head

Five 1 × 1 convolutional heads:

- `phi_mu_head`, `phi_logvar_head` — Gaussian parameters for the ordinal channel.
- `rho_mu_head`, `rho_logvar_head` — Gaussian parameters for the anomaly channel.
- `fg_head` — direct sigmoid for foreground confidence.

`logvar` heads are bias-initialised to `-2`, giving an initial standard deviation `exp(-1) ≈ 0.37`. The reparameterisation trick draws

```
z = μ + σ · ε,   ε ~ N(0, 1)
```

at training time; at inference the mean is used directly (deterministic). After sampling, bounded activations are applied:

```
d_φ = tanh(z_φ),     d_ρ = σ_s(z_ρ).
```

Symmetry in logit space keeps the KL distance consistent across the two anchored classes; asymmetry in output space carries confidence semantics directly.

### Structured KL prior

Per pixel, conditioned on the label `L_i`:

| Class y       | Prior on z_φ              | Prior on z_ρ              |
| :------------ | :------------------------ | :------------------------ |
| **A**         | N(+φ_0, σ_p²)             | N(-ρ_0, σ_p²)             |
| **B**         | N(-φ_0, σ_p²)             | N(-ρ_0, σ_p²)             |
| **C**         | N(0, 1)                   | N(+ρ_0, σ_p²)             |
| **Background**| N(0, 1)                   | N(0, 1)                   |

The KL loss averages the foreground and background sets separately and combines them with equal weight, preventing the 75–90 % background pixels from dominating the gradient.

### Anchor selection

The anchor magnitudes are bounded:

- **Upper bound (gradient saturation):** require `sech²(φ_0) ≥ 0.07`, giving `φ_0 ≤ 2.00`. Similarly for ρ_0 ≤ 4.0.
- **Lower bound (label noise):** boundary-label consistency 91.3 % implies η ≈ 0.087; `2φ_0 ≥ 2·Φ⁻¹(1 - η/2) + 3σ_p`. Combined: `φ_0 ≥ 0.78`, `ρ_0 ≥ 1.5`.

Selected values: **φ_0 = 2.0, ρ_0 = 3.0, σ_p = 0.135** (grid search; mAP@50 varies < 0.8 pp across the candidate set).

### Pixel-level label construction

From instance-level boxes `{b_j, y_j}`, the label map is built by **descending-area traversal** so smaller fruits overwrite larger co-located ones:

```
L_i = y_{j*(i)}    if i ∈ R(b_j) for some j,    j*(i) = argmin_{j : i ∈ R(b_j)} |R(b_j)|
L_i = -1           otherwise (background)
```

Hard rectangular filling introduces some edge-pixel label noise; the independent foreground Focal Loss on `d_fg` and the FG-gating inside downstream modules together suppress it.

## Module 2 — WaveFADC-OP

A two-layer descriptor-driven modulation acting on **orthogonal axes**:

```
LiftingWavelet  →  [LL, LH, HL, HH]
        │
        ▼ (Layer 1: within-band)
SpatialAdaptiveDilation × 4    ← (d_φ, d_ρ)
        │
        ▼ (Layer 2: across-band)
DescriptorBandRouter           ← (d_φ, d_ρ)
        │
        ▼
pixel_shuffle  →  residual  →  output
```

### Layer 1 — within-band: dilation-rate softmax mixing

For each candidate dilation `k ∈ {1, 2, 3, 4}` (or `{2, 3, 4, 5}` for LL):

```
logits_k = (b_r · d_ρ - b_p · |d_φ|) · (k - (K-1)/2),     softmax over k
```

`b_r, b_p ≥ 0` via softplus. The logit increases linearly with `k`, so positive `d_ρ` (anomaly evidence) biases toward larger dilations to capture defect context, while large `|d_φ|` (ordinal confidence) biases toward smaller dilations to preserve local texture.

### Layer 2 — across-band: sigmoid routing with learnable floor

```
raw_k       = route_net(d_φ, d_ρ)        # 4 channels
gate_k      = σ_s(raw_k) · (1 - floor) + floor,      floor ∈ [0.05, 0.25]
weight_k    = gate_k / Σ_j gate_j
```

The **sigmoid + learnable floor** is preferred over softmax because:

- Softmax's competitive mechanism drives weaker bands to zero gradient (a winner-takes-all collapse).
- Independent sigmoid gates keep every band in the active set; the floor guarantees a minimum 5 % weight, so gradients keep flowing even if a band is suppressed.

The route network's final layer is zero-initialised → `σ_s(0) = 0.5` → uniform start.

## Module 3 — C2PSA-OEA

### Mercer-kernel attention bias with non-negative weights

The bias added to scaled dot-product attention is a sum of two **non-negative** Mercer kernels:

```
bias(z_i, z_j) = k_linear(z_i, z_j) + k_RBF(z_i, z_j)

k_linear  = w_φ · d_{φ,i} d_{φ,j} + w_ρ · d_{ρ,i} d_{ρ,j}     (same-grade pulling)
k_RBF     = w_r · exp(- ‖z_i - z_j‖² / (2σ²))                  (neighbourhood smoothing)
```

with all kernel weights `w_φ, w_ρ, w_r ≥ 0` via softplus.

Design rationale:

- **Non-negative mixture weights** preserve a non-negative combination of the
  component kernels. Individual linear-kernel evaluations may be negative when
  ordinal descriptors have opposite signs; the constraint applies to learned
  kernel weights rather than every entry of the resulting bias matrix.
- **RBF replaces explicit distance penalty** — implements "near pulls together, far decouples" natively without a separate negative term.
- **Per-head kernel parameters** allow different heads to focus on different scales of grade interaction.
- **Foreground gating** `bias × (d_fg,i · d_fg,j)` zeroes the bias for background pixel pairs.

The C2PSA-OEA module is deployed at P5 (20 × 20 = 400 tokens), where a per-head bias matrix is 640 KB — manageable even on the Orin Nano.

## Module 4 — OGF-MR

### Descriptor-driven fusion routing

Position-wise fusion weights between the deep feature `x_d` and the shallow feature `x_s` along the top-down neck pathway:

```
r_s   = σ_s(g_θ(d_φ, d_ρ))          # routing-network output, [0, 1]
α     = 0.5 · σ_s(α_logit) ∈ (0, 0.5)    # learnable upper bound on shallow weight
w_s   = (1 - α) · r_s
w_d   = 1 - w_s
x     = w_d · x_d + w_s · x_s
out   = Proj(x) + x                  # residual reuses gated fusion
```

The routing-network's last layer is zero-initialised, so initially `r_s = 0.5` — depth and shallow contribute roughly equally.

### Auxiliary routing supervision

To accelerate the descriptor-driven router:

```
t_i = 0.8  if L_i = C
t_i = 0.2  if L_i ∈ {A, B}

L_route = BCE(σ_s(g_θ), t)   on the foreground set only
```

The target `0.8 / 0.2` (rather than `1.0 / 0.0`) preserves gradient activity on both branches. This loss is auxiliary; the router itself is fully end-to-end trained.

### Stop-gradient probe heads

Two 1 × 1 probe heads predict `(d_φ, d_ρ)` from the deep and shallow features respectively, trained with **stop-gradient on the target side**:

```
L_probe = ‖probe_d(x_d) - sg(d_φρ)‖² + ‖probe_s(x_s) - sg(d_φρ)‖²
```

Probes are **training-only** (do not affect routing or inference output) and supply a direct gradient channel to the deep / shallow features.

## Module 5 — Detect-HOD

### FiLM modulation (architectural bottleneck)

Before entering the discrimination branches at each scale, the classification feature is modulated by FiLM with `d_local` interpolated to that scale:

```
f'_cls = f_cls ⊙ (1 + scale(d_local)) + shift(d_local)
```

The FiLM generator's final layer is **zero-initialised** so the mapping starts as the identity. During training, the shallow grade prior is gradually injected, providing cross-layer information compensation to the deep feature.

This makes Detect-HOD **architecturally dependent** on OOM: passing `d_global=None` is equivalent to setting `scale=0, shift=0`, which is the no-modulation baseline.

### Multi-prototype anomaly branch

Four prototypes (one per Grade-C subtype: russet, bruise, deformity, pest damage):

```
d_k    = (1/D) ‖f - p_k‖²              # dimension-normalised
ℓ^def_k = -d_k / τ,    τ = clamp(exp(log τ), 0.1, 10.0)
```

The branch outputs subclass logits for the auxiliary defect-CE loss. Aggregation to a scalar anomaly logit via **log-sum-exp**:

```
η_base = log Σ_k exp(ℓ^def_k)
```

- As `τ → 0⁺`: `η_base → -(1/τ) · min_k d_k` (hard nearest-prototype).
- As `τ → ∞`: `η_base → log K` (uniform mixture).
- `K = 1`: degenerates exactly to single-prototype distance, recovering the simpler baseline cleanly.

### Ordinal branch

```
o_base = u_ord^T f'_cls + b(f'_cls) - θ
```

with learnable threshold `θ` and a 1 × 1 convolutional bias `b(·)`.

### Cross-branch linear coupling

To relax the conditional-independence assumption between the two branches:

```
o_final = o_base + γ_{a→o} · η_base
η_final = η_base + γ_{o→a} · o_base
```

The right-hand sides contain **base terms only**, so this is a one-shot
linear mixture rather than a fixed-point solve. Both coefficients are mapped
through `0.5 · tanh(·)` into `[-0.5, 0.5]` and initialised at zero.

### Identifiability of the coupling coefficients

The supports of the two supervision signals are disjoint:

- `L_ord` accumulates gradients only on `¬C` samples and back-propagates to `γ_{a→o}` exclusively through `o_final`.
- `L_ano` accumulates gradients over the full foreground on the binary anomaly task and back-propagates to `γ_{o→a}` exclusively through `η_final`.

The two paths do not intersect in the forward graph, so no degenerate configuration leaves the joint loss invariant. Empirically across five seeds the coefficients settle at `γ_{a→o} = 0.12 ± 0.02` and `γ_{o→a} = 0.08 ± 0.01` with non-overlapping intervals and shared sign.

### Nested-sigmoid probability composition

```
P_A = σ_s(-η_final) · σ_s(o_final)
P_B = σ_s(-η_final) · (1 - σ_s(o_final))
P_C = 1 - σ_s(-η_final)
```

## Algebraic properties of the head

### Property 1 — probability normalisation

For any `η_final, o_final ∈ ℝ`:

```
P_A + P_B + P_C = σ_s(-η_final) · [σ_s(o_final) + (1 - σ_s(o_final))] + (1 - σ_s(-η_final))
                = σ_s(-η_final) · 1 + 1 - σ_s(-η_final)
                = 1.
```

This identity holds for **any** values of `γ_{a→o}, γ_{o→a}`: cross-branch
coupling does not alter probability normalisation. The smoke test in
`tests/test_smoke.py` verifies the identity numerically to a tolerance of
`1e-4` on random inputs.

### Property 2 — hierarchical rank consistency

Unlike a flat three-class softmax or CORAL's single-axis cumulative formulation, the A/B/C grade system carries:

- an **ordinal relation** between A and B,
- a **structural anomaly relation** between C and {A, B}.

Rank consistency must therefore be read **conditionally** under the hierarchy:

```
P(C)         = 1 - σ_s(-η_final),                     (marginal, anomaly branch)
P(A | ¬C)    = σ_s(o_final),                          (conditional, ordinal branch)
P(B | ¬C)    = 1 - σ_s(o_final).
```

The cumulative probabilities are then:

```
P(y ≤ A) = σ_s(-η_final) · σ_s(o_final)
P(y ≤ B) = σ_s(-η_final)
P(y ≤ C) = 1.
```

Since `σ_s(o_final) ∈ [0, 1]`:

```
P(y ≤ A) ≤ P(y ≤ B) ≤ P(y ≤ C) = 1.
```

with equality `P(y ≤ A) = P(y ≤ B)` exactly when `σ_s(o_final) = 1`, i.e. `o_final → +∞`. This is **hierarchical rank consistency**, distinct from CORAL's fully-ordered single-axis consistency: the order between A and B is conditional on being non-anomalous, while C is the structural upper bound of the hierarchy.

## Joint loss

```
L = L_box                                    (CIoU + DFL, external)
  + L_ord                                    (BCE on A/B regions after coupling)
  + L_ano                                    (BCE on FG with C as positive after coupling)
  + λ_d   · L_defect                         (4-way CE on C-region subtypes)
  + λ_m   · L_manifold                       (prototype separation + alignment)
  + λ_c   · L_cons                           (u_ord ↔ d_φ correlation)
  + λ_p   · L_probe                          (probe alignment, SG on target)
  + λ_r   · L_route                          (router auxiliary BCE)
  + anneal(t) · λ_KL · L_KL                  (structured OOM prior)
  + λ_fg · L_fg                              (foreground focal supervision)
```

The KL annealing schedule `λ_KL(t) = min(1, t / T_w) · λ_KL*` with `T_w = 10` and `λ_KL* = 0.01` prevents posterior collapse without leaving descriptors insufficiently discriminative.

## Prototype-manifold constraint (anti-collapse)

Without regularisation, the K prototypes of Detect-HOD may collapse onto one another or drift to irrelevant feature-space positions. The auxiliary `L_mani = L_sep + L_align` is provided:

- **Separation:** pairwise prototype distances must exceed a margin `m`.
- **Alignment:** each prototype must lie near at least one corresponding subtype's feature mean.

This is supplementary to the LSE-aggregation guarantees noted earlier.

---

For the empirical evidence supporting every design choice in this document — sensitivity sweeps, ablation tables, perturbation studies, linear probing — see Section 4 of the paper.
