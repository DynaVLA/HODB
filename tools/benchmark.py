"""Jetson Orin Nano pure-inference latency benchmark.

This utility times the model/engine forward path only. Serial end-to-end
latency and pipelined throughput require the complete camera and I/O pipeline
described in ``docs/DEPLOYMENT.md`` and are intentionally not estimated here.

The script supports two engine paths:

* ``--model best.pt``  — runs the PyTorch model through Ultralytics.
* ``--engine model.engine`` — runs a TensorRT engine through ``tensorrt``
                              and pycuda (requires JetPack 5.x with the
                              ``tensorrt`` Python package on the host).

Example
-------
::

    # On the Orin Nano under 15 W mode
    sudo nvpmodel -m 0          # 15 W
    sudo jetson_clocks
    python tools/benchmark.py --model best.pt --imgsz 640 --warmup 100 --iters 500

    # TensorRT INT8
    python tools/benchmark.py --engine yolo11-HODB.int8.engine \\
        --imgsz 640 --warmup 100 --iters 500
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO11-HODB Jetson Orin Nano latency benchmark',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--model', type=str,
                     help='PyTorch .pt checkpoint (run through Ultralytics)')
    src.add_argument('--engine', type=str,
                     help='TensorRT serialised engine (.engine)')

    p.add_argument('--imgsz', type=int, default=640,
                   help='Input image size')
    p.add_argument('--warmup', type=int, default=100,
                   help='Warm-up iterations (excluded from timing)')
    p.add_argument('--iters', type=int, default=500,
                   help='Timing iterations')
    p.add_argument('--device', type=str, default='0')
    return p.parse_args()


def benchmark_pytorch(model_path, imgsz, warmup, iters, device):
    """Pure-inference timing for a PyTorch model."""
    from hodb import register_hodb_modules
    register_hodb_modules()
    from ultralytics import YOLO

    wrapper = YOLO(model_path)

    if device == 'cpu':
        dev = torch.device('cpu')
    else:
        dev = torch.device(f'cuda:{device}')
    model = wrapper.model.to(dev).eval()
    dummy = torch.randn(1, 3, imgsz, imgsz, device=dev)

    print(f'Warming up for {warmup} iterations...')
    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
    if dev.type == 'cuda':
        torch.cuda.synchronize()

    print(f'Timing {iters} iterations...')
    timings = []
    with torch.inference_mode():
        for _ in range(iters):
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)

    return np.asarray(timings) * 1000.0


def benchmark_trt(engine_path, imgsz, warmup, iters):
    """Pure-inference timing for a TensorRT engine.

    Requires the ``tensorrt`` and ``pycuda`` packages on the host
    (installed by default on JetPack 5+).
    """
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
    except ImportError as e:
        print(f'[error] TensorRT runtime not available: {e}', file=sys.stderr)
        print('        Install JetPack 5+ on the Jetson host or run the '
              'PyTorch path via --model instead.', file=sys.stderr)
        sys.exit(1)

    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f, trt.Runtime(logger) as rt:
        engine = rt.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()


    bindings = []
    host_buffers = []
    cuda_buffers = []
    for i in range(engine.num_bindings):
        shape = tuple(context.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        host = np.zeros(shape, dtype=dtype)
        dev = cuda.mem_alloc(nbytes)
        bindings.append(int(dev))
        host_buffers.append(host)
        cuda_buffers.append(dev)


    inp_host = np.random.randn(1, 3, imgsz, imgsz).astype(host_buffers[0].dtype)
    cuda.memcpy_htod(cuda_buffers[0], inp_host)

    stream = cuda.Stream()

    print(f'Warming up for {warmup} iterations...')
    for _ in range(warmup):
        context.execute_async_v2(bindings, stream.handle)
    stream.synchronize()

    print(f'Timing {iters} iterations...')
    timings = []
    for _ in range(iters):
        t0 = time.perf_counter()
        context.execute_async_v2(bindings, stream.handle)
        stream.synchronize()
        timings.append(time.perf_counter() - t0)

    return np.asarray(timings) * 1000.0


def summarise(timings_ms):
    return {
        'mean_ms': float(np.mean(timings_ms)),
        'median_ms': float(np.median(timings_ms)),
        'p95_ms': float(np.percentile(timings_ms, 95)),
        'p99_ms': float(np.percentile(timings_ms, 99)),
        'std_ms': float(np.std(timings_ms)),
        'fps_mean': float(1000.0 / np.mean(timings_ms)),
        'fps_median': float(1000.0 / np.median(timings_ms)),
    }


def main():
    args = parse_args()
    if args.model:
        print(f'Benchmarking PyTorch model: {args.model}')
        t = benchmark_pytorch(args.model, args.imgsz, args.warmup, args.iters,
                              args.device)
    else:
        print(f'Benchmarking TensorRT engine: {args.engine}')
        t = benchmark_trt(args.engine, args.imgsz, args.warmup, args.iters)

    s = summarise(t)
    print('=' * 60)
    print(f'imgsz={args.imgsz}  warmup={args.warmup}  iters={args.iters}')
    print('-' * 60)
    print(f'  mean   : {s["mean_ms"]:7.2f} ms   ({s["fps_mean"]:6.1f} FPS)')
    print(f'  median : {s["median_ms"]:7.2f} ms   ({s["fps_median"]:6.1f} FPS)')
    print(f'  p95    : {s["p95_ms"]:7.2f} ms')
    print(f'  p99    : {s["p99_ms"]:7.2f} ms')
    print(f'  std    : {s["std_ms"]:7.2f} ms')
    print('=' * 60)
    print('Note: pure-inference latency only. End-to-end pipelined throughput')
    print('requires the full capture -> pre -> inf -> post -> I/O pipeline')
    print('described in docs/DEPLOYMENT.md.')


if __name__ == '__main__':
    main()
