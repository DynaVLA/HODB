"""
YOLO11-HODB inference entry point.

Run inference on a single image, a folder of images or a video, with
grade-coloured bounding boxes saved next to the source (green = A,
yellow = B, red = C).

Example
-------
::

    python tools/predict.py \\
        --model runs/train/yolo11_hodb/weights/best.pt \\
        --source path/to/images/ \\
        --conf 0.25 --iou 0.45 \\
        --save
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hodb import register_hodb_modules
register_hodb_modules()

from ultralytics import YOLO  # noqa: E402


GRADE_NAMES = ['A', 'B', 'C']
# BGR for OpenCV-style colour codes
GRADE_COLOURS = {
    0: (40, 200, 40),     # A — green
    1: (40, 220, 240),    # B — yellow
    2: (40, 40, 240),     # C — red
}


def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO11-HODB inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', type=str, required=True,
                   help='Path to a trained checkpoint (.pt)')
    p.add_argument('--source', type=str, required=True,
                   help='Image / folder / video path')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.25,
                   help='Confidence threshold for visualisation '
                        '(deployment recommendation)')
    p.add_argument('--iou', type=float, default=0.45,
                   help='NMS IoU threshold')
    p.add_argument('--device', type=str, default='0')
    p.add_argument('--save', action='store_true',
                   help='Save visualised predictions')
    p.add_argument('--save-txt', action='store_true',
                   help='Save predictions as YOLO-format .txt files')
    p.add_argument('--name', type=str, default='yolo11_hodb_predict')
    p.add_argument('--project', type=str, default='runs/predict')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f'[error] checkpoint not found: {args.model}', file=sys.stderr)
        sys.exit(1)

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt,
        name=args.name,
        project=args.project,
    )

    # Summary counts per grade
    counts = {name: 0 for name in GRADE_NAMES}
    for r in results:
        if r.boxes is None or r.boxes.cls is None:
            continue
        for c in r.boxes.cls.cpu().tolist():
            idx = int(c)
            if 0 <= idx < len(GRADE_NAMES):
                counts[GRADE_NAMES[idx]] += 1
    print('=' * 60)
    print('Inference finished.')
    print('=' * 60)
    print(f'Detections by grade: A={counts["A"]}, B={counts["B"]}, '
          f'C={counts["C"]}, total={sum(counts.values())}')


if __name__ == '__main__':
    main()
