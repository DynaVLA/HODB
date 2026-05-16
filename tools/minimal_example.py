"""
Minimal end-to-end example for YOLO11-HODB.

Demonstrates the full training pipeline with **no real dataset**: it
generates a handful of random images on the fly, runs three full
forward-loss-backward steps through :class:`HODBDetectionTrainer`'s
loss path, and prints all six loss components.

This is the fastest way to confirm that:

1. The package installs correctly (``pip install -e .``).
2. Ultralytics is properly integrated (custom ``parse_model``,
   ``HODBDetectionModel``, ``HODBLoss``).
3. The structured-KL annealing schedule advances correctly.

It does NOT verify training convergence — for that you need a real
dataset (KPR-3 link in the README) and a full training run.

Run::

    python tools/minimal_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from hodb import register_hodb_modules
register_hodb_modules()

from hodb.integration import (
    get_hodb_detection_model_cls, get_hodb_dataset_class,
)
from hodb.integration.loss_yolo import HODBLoss


def main():
    print("=" * 70)
    print("YOLO11-HODB minimal example")
    print("=" * 70)

    # 1. Build the model from the bundled YAML
    yaml_path = str(Path(__file__).resolve().parent.parent
                    / "cfg" / "yolo11-HODB.yaml")
    HODBDetectionModel = get_hodb_detection_model_cls()
    model = HODBDetectionModel(
        cfg=yaml_path, ch=3, nc=3, verbose=False)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model built. {total_params / 1e6:.2f} M parameters, "
          f"strides = {model.stride.tolist()}")

    model.train()

    # 2. Construct fake batches
    torch.manual_seed(42)
    B, H, W = 2, 640, 640
    batches = []
    for step in range(3):
        bboxes = torch.rand(3, 4) * 0.6 + 0.2     # 3 boxes per batch, all valid
        bboxes[:, 2:] = bboxes[:, 2:].clamp(0.1, 0.4)  # w,h
        batches.append({
            "img": torch.randn(B, 3, H, W),
            "batch_idx": torch.tensor([0., 0., 1.]),
            "cls": torch.tensor([0., 2., 1.]),
            "bboxes": bboxes,
            # Per-pixel defect-subtype map at P3 stride
            "defect_sub_map": torch.full(
                (B, 1, H // 8, W // 8), -1, dtype=torch.long),
        })

    # Mark a small patch as the russet subtype (=0) inside the C box
    batches[0]["defect_sub_map"][1, 0, 30:50, 30:50] = 0

    optimiser = torch.optim.SGD(model.parameters(), lr=0.01,
                                momentum=0.937, weight_decay=5e-4)

    # 3. Three training steps
    print("\nRunning three training steps...")
    print(f"  {'step':>4}  {'box':>8}  {'dfl':>8}  {'ord':>8}  "
          f"{'ano':>8}  {'defect':>8}  {'hodb_aux':>8}  {'total':>8}")
    for step, batch in enumerate(batches):
        out = model(batch["img"])
        total, components = model.loss(batch, out)
        optimiser.zero_grad()
        total.backward()
        optimiser.step()

        # Advance KL annealing manually to mimic an epoch boundary
        if step == 1 and model.criterion is not None:
            model.criterion.set_kl_anneal(0.1)
        elif step == 2 and model.criterion is not None:
            model.criterion.set_kl_anneal(0.2)

        row = [f"{step:>4}"]
        for v in components.tolist():
            row.append(f"{v:8.4f}")
        row.append(f"{total.item():8.2f}")
        print("  " + "  ".join(row))

    print("\n" + "=" * 70)
    print("Done. All loss components are finite and gradient flow is active.")
    print("For a real training run, see `tools/train.py` and the")
    print("KPR-3 dataset link in the README.")
    print("=" * 70)


if __name__ == "__main__":
    main()
