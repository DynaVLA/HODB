# Frequently asked questions

## What does HODB mean?

HODB denotes hierarchical ordinal detection with a bottleneck. The bottleneck
produces the shared ordinal–anomaly descriptor field, while the hierarchical
head factorises the grade decision into C versus non-C followed by A versus B.

## How does the method differ from conventional multi-task learning?

Naive-MTL, GradNorm and PCGrad share a backbone and address task interaction
through loss construction or gradient optimisation. HODB additionally
supervises an explicit spatial descriptor field and uses that same field to
condition four later detector stages. The distinction is architectural rather
than a claim that optimisation-based controls are interchangeable with the
descriptor mechanism.

## Can OOM be used without the four downstream consumers?

Yes. The OOM-only ablation reaches 89.3 ± 0.3 mAP@50 compared with
88.6 ± 0.3 for YOLOv11n, a gain of 0.7 points. The larger gain appears only
after later stages consume the field.

## Why do the three probabilities always sum to one?

Let `q = sigmoid(-eta_final)` be the non-C probability and
`a = sigmoid(o_final)` the conditional A probability. Detect-HOD assembles

```text
P_A = q a
P_B = q (1 - a)
P_C = 1 - q.
```

Therefore `P_A + P_B + P_C = 1` for any finite logits and for any learned
cross-branch coupling coefficients.

## What does the cross-branch coupling do?

Before probability assembly, the anomaly and ordinal logits exchange limited
linear evidence:

```text
eta_final = eta_base + gamma_o2a o_base
o_final   = o_base   + gamma_a2o eta_base,
```

where each `gamma` is constrained to `[-0.5, 0.5]`. This is a linear coupling
between the two logit branches; it is not a copula model.

## Why use log-sum-exp for the defect prototypes?

For defect logits `l_k` and temperature `tau`, the anomaly evidence is

```text
eta_base = tau log sum_k exp(l_k / tau).
```

As `tau` approaches zero, the expression approaches the largest defect logit.
With a single prototype it reduces exactly to that prototype's logit.

## How is the structured prior parameterised?

The tight class-conditional prior has standard deviation
`sigma_p = 0.135`, hence log-variance `2 log(0.135)`. This is separate from the
posterior head's initial log-variance bias of -2.0.

## How are Grade-C subtypes kept aligned under augmentation?

The dataset loader converts the four C subtypes to temporary transform-time
class IDs before Mosaic, MixUp or affine transforms. During collation it
decodes those IDs back to top-level class C and rasterises a separate subtype
map. Rasterising before geometry transforms would misalign subtype targets.

## How is the prototype learning-rate multiplier applied?

`HODBDetectionTrainer` creates a separate SGD parameter group for parameters
whose names contain `proto`, with learning rate three times the base rate.
The integration test checks this group when Ultralytics is available.

## Why can 35.6 ms serial latency coexist with 42 FPS?

The two values describe different execution modes. A 35.6 ms serial
end-to-end frame takes 28.1 FPS when stages execute sequentially. The 42 FPS
result is steady-state pipelined throughput when capture, preprocessing,
inference, postprocessing and I/O overlap.

## Where is KPR-3?

The dataset is linked from the main
[README](../README.md#dataset). Its labels use the study-specific A/B/C
shorthand defined with reference to DB65/T 4295-2020 and GB/T 19859-2005.

## How should five-seed statistics be reproduced?

Run every compared method with seeds 42, 123, 456, 789 and 2025. Use paired
seed-wise differences for 10,000 paired-bootstrap resamples and paired
t-tests, then apply Holm correction across the baseline family.

Questions not covered here can be filed at
[github.com/DynaVLA/HODB/issues](https://github.com/DynaVLA/HODB/issues).
