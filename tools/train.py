"""
YOLO11-HODB training entry point.

Uses :class:`HODBDetectionTrainer` which wires the five HODB modules
into Ultralytics' training framework via:

- :class:`HODBDetectionModel`  — custom ``parse_model`` and joint loss
- :class:`HODBDataset`         — per-pixel ``defect_sub_map``
- :class:`HODBLoss`            — CIoU + DFL + ordinal/anomaly/defect/manifold

Example
-------
::

    python tools/train.py \\
        --model cfg/yolo11-HODB.yaml \\
        --data cfg/kpr3.yaml \\
        --epochs 150 \\
        --batch 32 \\
        --imgsz 640 \\
        --device 0 \\
        --seed 42

The training recipe follows the paper: SGD with momentum 0.937 and
weight decay 5e-4, cosine LR schedule starting from 0.01, mosaic +
mixup augmentation, 150 epochs.

Loss components reported during training
----------------------------------------
- ``box``      : CIoU bounding-box loss
- ``dfl``      : Distribution-focal loss
- ``ord``      : Ordinal A/B BCE (Section 3.4)
- ``ano``      : Anomaly C BCE
- ``defect``   : Defect-subtype CE (4-way over Grade-C subtypes)
- ``hodb_aux`` : Aggregated structured-KL + foreground-focal +
                 probe + route + consistency auxiliary terms
"""
import argparse
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hodb import register_hodb_modules
register_hodb_modules()

from hodb.integration import get_hodb_trainer_class


def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO11-HODB training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', type=str, default='cfg/yolo11-HODB.yaml',
                   help='Path to the YOLO11-HODB YAML configuration')
    p.add_argument('--data', type=str, required=True,
                   help='Path to the dataset YAML (Ultralytics format)')
    p.add_argument('--epochs', type=int, default=150,
                   help='Total training epochs')
    p.add_argument('--batch', type=int, default=32,
                   help='Per-device batch size')
    p.add_argument('--imgsz', type=int, default=640,
                   help='Training image size')
    p.add_argument('--device', type=str, default='0',
                   help='Device(s): "0", "0,1" or "cpu"')
    p.add_argument('--workers', type=int, default=8,
                   help='DataLoader workers per rank')
    p.add_argument('--seed', type=int, default=42,
                   help='Random seed (use 42/123/456/789/2025 to reproduce '
                        'the 5-seed runs reported in the paper)')
    p.add_argument('--lr0', type=float, default=0.01,
                   help='Initial learning rate')
    p.add_argument('--momentum', type=float, default=0.937,
                   help='SGD momentum')
    p.add_argument('--weight-decay', type=float, default=5e-4,
                   help='Weight decay')
    p.add_argument('--kl-warmup-epochs', type=int, default=10,
                   help='Length of the KL annealing warm-up (paper: 10)')
    p.add_argument('--prototype-lr-mult', type=float, default=3.0,
                   help='Learning-rate multiplier for Detect-HOD prototypes')
    p.add_argument('--name', type=str, default='yolo11_hodb',
                   help='Run name (under runs/train/)')
    p.add_argument('--project', type=str, default='runs/train',
                   help='Project directory')
    p.add_argument('--resume', action='store_true',
                   help='Resume the last unfinished run')
    p.add_argument('--patience', type=int, default=50,
                   help='Early-stop patience (epochs without improvement)')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f'[error] model YAML not found: {args.model}', file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.data):
        print(f'[error] data YAML not found: {args.data}', file=sys.stderr)
        sys.exit(1)

    HODBDetectionTrainer = get_hodb_trainer_class()

    overrides = dict(
        model=args.model,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        lr0=args.lr0,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        name=args.name,
        project=args.project,
        resume=args.resume,
        cos_lr=True,
        patience=args.patience,
        optimizer='SGD',

        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
    )

    overrides['kl_warmup_epochs'] = args.kl_warmup_epochs
    overrides['prototype_lr_mult'] = args.prototype_lr_mult

    trainer = HODBDetectionTrainer(overrides=overrides)
    trainer.train()
    print('=' * 60)
    print('Training finished.')
    print('=' * 60)


if __name__ == '__main__':
    main()
