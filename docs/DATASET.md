# Dataset guide — KPR-3 and beyond

This document covers the KPR-3 dataset (Korla Pear three-grade) and the protocol for adapting the model to your own three-grade fruit datasets.

## Table of contents

- [KPR-3 overview](#kpr-3-overview)
- [Folder layout](#folder-layout)
- [Label format](#label-format)
- [Dataset YAML for Ultralytics](#dataset-yaml-for-ultralytics)
- [Annotation protocol](#annotation-protocol)
- [Inter-annotator agreement](#inter-annotator-agreement)
- [Cross-dataset benchmarks](#cross-dataset-benchmarks)
- [Adapting to your own data](#adapting-to-your-own-data)

## KPR-3 overview

KPR-3 (Korla Pear, three-grade) was constructed for this work. It comprises **3 826 images** and **12 458 annotated instances** of Korla fragrant pears (*Pyrus sinkiangensis* Yü) photographed in three orchards in southern Xinjiang.

📥 **Download (Google Drive):** [https://drive.google.com/drive/folders/1POd5FAf2_689JIsejaQ9Uh0xW5fgUKSC](https://drive.google.com/drive/folders/1POd5FAf2_689JIsejaQ9Uh0xW5fgUKSC?usp=drive_link)

After download, extract into the repository's `datasets/` directory and confirm the layout matches [`cfg/kpr3.yaml`](../cfg/kpr3.yaml).

| Subset    | Orchard       | Images | Instances | Grade-A | Grade-B | Grade-C | Role                          |
| :-------- | :------------ | :----: | :-------: | :-----: | :-----: | :-----: | :---------------------------- |
| **Train** | Puhui         | 2 679  | 8 730     | 3 180   | 3 419   | 2 131   | Model training                |
| **Val**   | Heshilike     | 574    | 1 872     | 681     | 732     | 459     | Hyperparameter selection      |
| **Test**  | Awati         | 573    | 1 856     | 671     | 720     | 465     | Final in-domain evaluation    |
| **Total** | —             | 3 826  | 12 458    | 4 532   | 4 871   | 3 055   | —                             |

The same-orchard temporal evaluation uses an additional 2025 Puhui set of
612 images and 2,038 instances. It is not part of the 3,826-image KPR-3 total.
When that set is present, evaluate it with
`tools/val.py --split test_cross_season`.

### Key properties

- **Orchard-disjoint split.** No image from the same orchard appears in more than one of train / val / test. This guarantees the test accuracy measures cross-orchard generalisation, not memorisation of orchard-specific backgrounds.
- **Three illumination regimes**, captured at:
  - Morning: 08:00–10:00, 15–30 klx
  - Midday: 12:00–14:00, 60–100 klx
  - Late afternoon: 17:00–19:00, 8–20 klx
- **Grade-C subtypes** (four): russet, bruise, deformity, pest damage — annotated as auxiliary subtype labels for the multi-prototype anomaly branch of Detect-HOD.

### Grading taxonomy

The annotation protocol was developed with reference to **DB65/T 4295—2020**
and **GB/T 19859—2005**. A, B and C are study-specific operational labels,
not verbatim grade symbols from either standard.

| Grade | Definition                                                       |
| :---: | :--------------------------------------------------------------- |
| **A** | Regular shape, uniform colour, no visible blemish                |
| **B** | Mild deviation in shape or colour, no structural defect           |
| **C** | Identifiable surface defect (4 subtypes; **not** picked for sale) |

## Folder layout

The package expects the standard Ultralytics layout:

```
datasets/kpr3/
├── images/
│   ├── train/                  # 2 679 JPGs from Puhui orchard
│   │   ├── puhui_20240821_0001.jpg
│   │   └── ...
│   ├── val/                    # 574 JPGs from Heshilike orchard
│   │   └── ...
│   └── test/                   # 573 JPGs from Awati orchard
│       └── ...
├── labels/
│   ├── train/                  # one .txt per image, same basename
│   │   ├── puhui_20240821_0001.txt
│   │   └── ...
│   ├── val/
│   └── test/
└── kpr3.yaml                   # Ultralytics dataset descriptor (below)
```

KPR-3 image filenames embed the orchard code, capture date and a four-digit
sequence. Other naming conventions are valid when image and label basenames
match.

## Label format

We use the standard Ultralytics YOLO format: one `.txt` per image, one line per instance, with class IDs:

| Class ID | Grade |
| :------: | :---: |
| 0        | A     |
| 1        | B     |
| 2        | C     |

```
<class_id> <cx> <cy> <w> <h>
```

All four geometry values are normalised to `[0, 1]` against the image width / height.

Example (one Grade-A and one Grade-C instance):

```
0 0.412 0.385 0.118 0.142
2 0.682 0.611 0.097 0.116
```

### Grade-C subtype labels (optional, used only by the multi-prototype branch)

For each Grade-C instance, a subtype label may be provided as a sixth column:

| Subtype ID | Defect type   |
| :--------: | :-----------: |
| 0          | russet        |
| 1          | bruise        |
| 2          | deformity     |
| 3          | pest damage   |

When the sixth column is present, the loader builds `defect_sub_map` automatically. When it is absent, the loss falls back to `L_defect = 0` and the anomaly branch is supervised purely by the binary `L_ano`.

## Dataset YAML for Ultralytics

The `kpr3.yaml` file consumed by `tools/train.py` and `tools/val.py`:

```yaml
# kpr3.yaml — Ultralytics dataset descriptor for KPR-3
path: /absolute/path/to/datasets/kpr3
train: images/train
val:   images/val
test:  images/test

nc: 3                       # number of grades
names: [ 'A', 'B', 'C' ]    # display order corresponds to class IDs 0, 1, 2

# Optional: subtype lookup table for Grade-C
defect_subtypes:
  0: russet
  1: bruise
  2: deformity
  3: pest_damage
```

Save this anywhere convenient (it does **not** need to live inside the `datasets/` tree) and pass its path to the `--data` argument.

## Annotation protocol

Annotations were carried out independently by three trained annotators using
the operational protocol derived from the two standards above. Each instance
received:

1. A bounding box (axis-aligned, tight to the fruit silhouette).
2. A grade label A / B / C.
3. For Grade-C instances, one of the four defect subtype labels.
4. An occlusion-status flag: none / moderate / heavy.

Disagreements were resolved by majority vote. The cross-season test set (Puhui 2025) followed the same protocol with the same three annotators.

## Inter-annotator agreement

| Metric                                       | Value                                             |
| :------------------------------------------- | :------------------------------------------------ |
| Bounding-box IoU ≥ 0.75 agreement            | 95.2 % (Fleiss κ = 0.89, 95 % CI [0.88, 0.90])    |
| Grade label A / B / C agreement              | 91.3 % (Fleiss κ = 0.84, 95 % CI [0.82, 0.85])    |
| Occlusion-status agreement                   | 94.6 % (Fleiss κ = 0.82, 95 % CI [0.80, 0.84])    |
| Item-level overall                           | 93.7 %                                            |
| Instance-level overall                       | 87.8 %                                            |

The 91.3 % A / B / C agreement corresponds to a label-noise rate η ≈ 0.087, which is what the OOM anchor-magnitude bound in [`ARCHITECTURE.md`](ARCHITECTURE.md#anchor-selection) uses to derive `φ_0 ≥ 0.78` and `ρ_0 ≥ 1.5`.

## Cross-dataset benchmarks

Beyond KPR-3, the paper evaluates on three public datasets to assess engineering adaptability:

| Dataset          | Domain    | Original labels         | Re-mapped to KPR-3 scheme                            |
| :--------------- | :-------- | :---------------------- | :--------------------------------------------------- |
| Ripeness Apple   | Apple     | Good / Green / Bad      | Good → A, Green → B, Bad → C                         |
| Tomato Ripeness  | Tomato    | Fully / Half / Green    | Fully → A, Half → B, Green → C (see paper Appendix A.4) |
| CitDet           | Citrus    | binary fruit-vs-bg      | Re-annotated by two authors into A / B / C, Cohen κ = 0.78 |

The public datasets have different three-level visual semantics from KPR-3.
Their results should therefore be read as **engineering adaptability** rather
than direct transfer of the KPR-3 grade definitions.

## Adapting to your own data

If your dataset has the same A / B / C three-grade structure with Grade-C as a defect anomaly, you only need to:

1. **Re-organise files** into the `images/<split>` and `labels/<split>` layout above.
2. **Write a YAML** identical to `kpr3.yaml` with your `path`, `train`, `val`, `test` keys.
3. **Re-anchor the structured KL prior** if the label-noise rate of your data differs substantially:
   - Re-derive `φ_0, ρ_0` from your A/B-boundary consistency η using the bounds in [`ARCHITECTURE.md`](ARCHITECTURE.md#anchor-selection).
   - Adjust the `phi_target_val` and `rho_target_val` arguments of `structured_kl_loss` accordingly.

If your dataset has fewer or more than four Grade-C subtypes, change `num_defects` in `Detect_HOD` (or the wrapper) accordingly; the multi-prototype branch generalises smoothly between `K = 1` (single prototype, degenerates to nearest-distance) and arbitrary `K`.

If a grading scheme has more than three top-level grades, the present
nested-sigmoid head is not directly applicable. Its guarantees rely on a
two-stage decision chain over three classes; additional grades require an
extended nested decomposition.

---

For the full annotation guidelines, including the visual reference cards used to disambiguate adjacent grades, please contact the authors of the paper.
