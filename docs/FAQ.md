# Frequently asked questions

## General

### Q. What does HODB stand for?

**H**ierarchical **O**rdinal **D**etection with **B**ottleneck. The "B" comes from the variational information *bottleneck* that produces the shared descriptor field, and the "Hierarchical Ordinal" captures the two-stage decision chain — anomaly first, ordinal second — that the detection head implements.

### Q. How does this differ from a standard multi-task learning approach?

Multi-task learning approaches (GradNorm, PCGrad, Naïve-MTL) address task conflict either by re-weighting losses or by adjusting gradients. They share **features**: a single backbone produces a feature map consumed by separate task heads. The shared upstream is shaped only by the end-to-end task loss.

YOLO11-HODB shares the **prior**: a dedicated module (OOM) generates a descriptor field with pixel-level semantic supervision and a structured KL prior that anchors A, B, C and background to distinct regions of latent space. Four heterogeneous downstream operators consume the same field through four independent mathematical forms, and OOM concurrently receives back-propagated gradients from all four pathways.

Empirically, on KPR-3 the method beats Naïve-MTL by 4.3 pp mAP@50, GradNorm by 2.4 pp and PCGrad by 2.0 pp — the gains are independent of MTL gradient-conflict mitigation.

### Q. Can I use the OOM module without the four downstream adapters?

Yes — the B0 ablation in the paper does exactly this. OOM is supervised by the structured-KL prior loss and the foreground Focal Loss, with no back-propagation from any downstream consumer. The gain is modest (+0.8 pp mAP@50 over baseline) because without consumers the descriptor field's grade semantics are not amplified downstream. The marginal contribution of OOM grows monotonically along the information flow as more adapters are added (paper Table 9, linear-probe panel).

## Architecture and implementation

### Q. The detection head's nested-sigmoid guarantees probability normalisation — does that hold under the bidirectional copula?

Yes. The algebraic identity `P_A + P_B + P_C ≡ 1` holds for *any* values of `η_final, o_final ∈ ℝ`, and therefore for *any* values of the coupling coefficients `γ_{a→o}, γ_{o→a}`. The cross-branch linear mixture changes the values of `η_final` and `o_final` but does not change the algebraic form of the nested sigmoid. The smoke test in `tests/test_smoke.py` verifies this numerically.

### Q. Why log-sum-exp aggregation for the multi-prototype anomaly branch?

LSE recovers two limits cleanly via the temperature `τ`:

- `τ → 0⁺`: `η_base → -(1/τ) · min_k d_k` — hard nearest-prototype assignment.
- `τ → ∞`: `η_base → log K` — uniform mixture.
- `K = 1`: exact degenerate form `η_base = ℓ^def_0`, identical to single-prototype distance.

This continuous interpolation between hard and soft assignment, plus the smooth `K = 1` fallback, is what justifies the LSE choice over arbitrary max / mean alternatives.

### Q. Why is the FiLM generator's last layer zero-initialised?

To start training as the identity mapping. The shallow grade prior encoded by OOM is gradually injected as `scale` and `shift` grow away from zero, providing cross-layer compensation **without** disrupting the deep classification feature at the start of training. This is the standard FiLM init pattern; we follow it deliberately.

### Q. The structured KL prior assigns Grade-C to `N(0, 1)` on the φ channel, not to a specific anchor. Why?

The φ channel encodes the **ordinal axis between A and B**, on which C does not lie naturally — Grade C is a *structural anomaly*, separate from the A→B continuum. Assigning C to `N(0, 1)` rather than to `+φ_0` or `-φ_0` lets the network express "C is off the ordinal axis" rather than "C is at one end of it". Paper Table A5b reports the ablation: anchoring C at `-φ_0`, `+φ_0` or `N(0, σ_p²)` all underperform the `N(0, 1)` choice by 0.4–1.1 pp.

### Q. What is the role of the auxiliary probe heads in OGF-MR?

The probes train *the deep and shallow features* to be predictive of the OOM descriptor channels, with stop-gradient on the descriptor side. This supplies a direct gradient channel from the descriptor to the features being fused, accelerating convergence of the descriptor-feature alignment. The probes themselves do **not** participate in routing or inference — they are training-only.

## Training

### Q. Training reaches the baseline accuracy after 80 epochs but my run plateaus much later. What's happening?

The paper reports that the full model reaches YOLOv11n's 150-epoch final accuracy at approximately 80 epochs (paper Fig. 8). If your run hits this milestone significantly later, check:

1. **Module registration.** `register_hodb_modules()` must run before model construction. If it didn't, the YAML's HODB layer names fall back silently to standard YOLO components, and you're effectively training a vanilla YOLOv11n.
2. **KL annealing.** The warm-up `T_w = 10` epochs is essential. Without it (`T_w = 0`), the KL term immediately suppresses descriptor variance and convergence is slowed by ≈ 30 %.
3. **Prototype LR multiplier.** The 3× LR on prototypes accelerates Grade-C learning; verify your optimiser builds two parameter groups.

### Q. Can I train at a lower resolution to save GPU memory?

The 640 × 640 resolution was chosen so that the OOM module's 7 × 7 receptive field at the P2 stage corresponds to ≈ 28 × 28 pixels in image coordinates, large enough to cover a fruit's contour but smaller than a typical fruit. At lower input resolutions the receptive field correspondence shrinks proportionally, and OOM no longer "sees" enough fruit context. We recommend staying at 640 × 640. If you must drop to 512 or below, increase the OOM dilation rate to compensate.

### Q. How do I add a new Grade-C subtype?

Increase `num_defects` in the Detect-HOD configuration:

```python
det = Detect_HOD(nc=3, hidc=128, ch=ch, num_defects=5)   # was 4
```

Update the dataset's subtype labels to use class IDs 0…4. The multi-prototype branch handles arbitrary `K` smoothly; the only design constraint is `K ≥ 1`.

## Evaluation

### Q. How was the 5-seed paired bootstrap performed?

For each pair (baseline, ours):

1. Compute the per-seed mAP@50 difference `Δ_s = mAP_ours(seed_s) − mAP_baseline(seed_s)` for `s ∈ {42, 123, 456, 789, 2025}`.
2. Resample the 5-element vector `Δ` with replacement 10 000 times.
3. The 95 % CI is the 2.5th and 97.5th percentile of the resampled means.

This is paired because baselines and ours use the **same** seed for the same sample. The Hedges-corrected paired `d = mean(Δ) / SD(Δ) · (1 − 3 / (4n − 5))` is reported as a supplementary effect-size measure; with `n = 5` the per-seed variance only captures training stochasticity, so `d` is systematically inflated and should not be over-interpreted.

### Q. Why are the Hedges-corrected `d` values so large (4.8–8.7)?

Because the 5-seed variance reflects only random-seed effects under a fixed training pipeline and architecture. Per-seed predictions are highly correlated, the standard deviation of the differences is small, and `d` divides by that small denominator. Cohen's conventional "large effect" threshold of 0.8 is calibrated for between-subjects designs, not paired same-pipeline comparisons. **Treat Δ and its 95 % CI as the primary measure of difference; report `d` only as supplementary.**

## Deployment

### Q. Will INT8 quantisation hurt my orchard accuracy?

The paper reports a 0.9-point FP32 → INT8 drop on KPR-3 (94.0 → 93.1). The drop concentrates on samples near the A/B boundary and **does not affect** the binary picking decision (A/B → pick, C → leave). For a picker robot, this is essentially free.

If your downstream task requires the full A / B / C breakdown (e.g. yield estimation by grade), INT8 still suffices: per-grade AP at INT8 drops by ≤ 1.4 pp on Grade-B (the most-affected class).

### Q. How do I run on a Jetson Xavier NX / AGX Orin?

The pipeline is identical to Orin Nano; only the power budget changes:

- **Xavier NX** (15 W): expect ≈ 35 FPS pipelined at INT8 (5–7 FPS slower than Orin Nano due to older Volta architecture).
- **AGX Orin** (30 W): expect ≈ 90 FPS pipelined at INT8 (over 2× faster than Orin Nano).

The same `tools/export.py` and TensorRT engine-build steps apply.

### Q. Can I deploy on a CPU-only device?

The base YOLOv11n architecture exports to ONNX Runtime / OpenVINO cleanly, but our HODB modules introduce GroupNorm, custom attention with kernel bias, and the FiLM modulation — these compile but the CPU latency on a typical Intel i7 ranges 250–400 ms per frame. **CPU deployment is not recommended for real-time picking robots**, but is viable for offline grading-line auditing.

## Reproducibility

### Q. I am getting slightly different accuracy than the paper. Is something wrong?

Small variations (± 0.5 pp) across runs are expected due to:

- GPU non-determinism in CUDA matmul backends, especially with FP16/AMP.
- Different PyTorch / CUDA / cuDNN versions.
- Different hardware (the paper used RTX 4090; A100 or H100 may produce ± 0.3 pp drift even at identical seeds).

For exact bit-for-bit reproducibility, follow:

```python
import torch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Note that deterministic mode is ~20 % slower; use it only for verification runs, not for the full 5-seed evaluation.

### Q. Where is the KPR-3 dataset itself?

The dataset is not distributed in this repository. Please contact the paper authors directly for access — there is a data-use agreement covering orchard-location anonymisation that we cannot waive automatically.

### Q. Will you support other fruits in future releases?

Cross-cultivar extension is one of the four follow-up directions in Section 5.3 of the paper. We plan to expand KPR-3 into a multi-year, multi-cultivar dataset and re-evaluate the optimal anchor positions of the structured KL prior under the broader distribution. No timeline yet.

---

If your question isn't covered here, please [open an issue](https://github.com/YOUR_GITHUB_USER/YOLO11-HODB/issues).
