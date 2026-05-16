"""
YOLO11-HODB validation entry point.

Computes mAP@50, mAP@50:95, precision, recall and per-class AP on
a dataset split (val by default; pass ``--split test`` for the
final test-set evaluation).

Example
-------
::

    python tools/val.py \\
        --model runs/train/yolo11_hodb/weights/best.pt \\
        --data cfg/kpr3.yaml \\
        --split test \\
        --imgsz 640 \\
        --device 0
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hodb import register_hodb_modules
register_hodb_modules()

from ultralytics import YOLO  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO11-HODB validation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', type=str, required=True,
                   help='Path to a trained checkpoint (.pt)')
    p.add_argument('--data', type=str, required=True,
                   help='Path to the dataset YAML (Ultralytics format)')
    p.add_argument('--split', type=str, default='val',
                   choices=['val', 'test'],
                   help='Which split to evaluate on')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', type=str, default='0')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--conf', type=float, default=0.001,
                   help='Confidence threshold for AP computation '
                        '(default 0.001, COCO convention)')
    p.add_argument('--iou', type=float, default=0.6,
                   help='IoU threshold for NMS during validation')
    p.add_argument('--save-json', action='store_true',
                   help='Dump predictions in COCO JSON format')
    p.add_argument('--name', type=str, default='yolo11_hodb_val')
    p.add_argument('--project', type=str, default='runs/val')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f'[error] checkpoint not found: {args.model}', file=sys.stderr)
        sys.exit(1)

    model = YOLO(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        save_json=args.save_json,
        name=args.name,
        project=args.project,
    )
    print('=' * 60)
    print(f'Validation on split = {args.split}')
    print('=' * 60)
    print(f'mAP@50      : {metrics.box.map50:.4f}')
    print(f'mAP@50:95   : {metrics.box.map:.4f}')
    print(f'Precision   : {metrics.box.mp:.4f}')
    print(f'Recall      : {metrics.box.mr:.4f}')
    # Per-class breakdown for the three grades
    if hasattr(metrics.box, 'maps'):
        names = ['A', 'B', 'C']
        for i, name in enumerate(names):
            if i < len(metrics.box.maps):
                print(f'AP   Grade-{name}: {metrics.box.maps[i]:.4f}')


if __name__ == '__main__':
    main()
