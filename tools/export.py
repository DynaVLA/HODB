"""
YOLO11-HODB export tool.

Exports a trained checkpoint to ONNX or other Ultralytics-supported
formats. The default opset 17 covers all operators we use, including
the GroupNorm and SiLU activations inside the HODB modules.

For TensorRT INT8 deployment, export to ONNX first with this script,
then build the engine on the target device with ``trtexec`` — see
``docs/DEPLOYMENT.md`` for the Jetson Orin Nano recipe.

Example
-------
::

    python tools/export.py \\
        --model runs/train/yolo11_hodb/weights/best.pt \\
        --format onnx \\
        --opset 17 \\
        --simplify
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hodb import register_hodb_modules
register_hodb_modules()

from ultralytics import YOLO  # noqa: E402


SUPPORTED_FORMATS = ['onnx', 'torchscript', 'openvino', 'engine',
                     'coreml', 'tflite']


def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO11-HODB model export',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', type=str, required=True,
                   help='Path to a trained checkpoint (.pt)')
    p.add_argument('--format', type=str, default='onnx',
                   choices=SUPPORTED_FORMATS,
                   help='Output format')
    p.add_argument('--imgsz', type=int, default=640,
                   help='Inference image size')
    p.add_argument('--batch', type=int, default=1,
                   help='Static batch size for the exported model')
    p.add_argument('--opset', type=int, default=17,
                   help='ONNX opset version (only for --format onnx)')
    p.add_argument('--simplify', action='store_true',
                   help='Run onnx-simplifier on the exported graph')
    p.add_argument('--dynamic', action='store_true',
                   help='Allow dynamic input shapes (incompatible with '
                        'some TensorRT calibration flows)')
    p.add_argument('--half', action='store_true',
                   help='Export FP16 weights')
    p.add_argument('--device', type=str, default='0')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        print(f'[error] checkpoint not found: {args.model}', file=sys.stderr)
        sys.exit(1)

    if args.dynamic and args.format == 'engine':
        print('[warn] dynamic shapes can complicate INT8 calibration; '
              'consider --batch 1 with static shapes.', file=sys.stderr)

    model = YOLO(args.model)
    out_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        batch=args.batch,
        opset=args.opset,
        simplify=args.simplify,
        dynamic=args.dynamic,
        half=args.half,
        device=args.device,
    )
    print('=' * 60)
    print(f'Exported to: {out_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()
