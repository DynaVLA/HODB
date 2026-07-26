# Jetson Orin Nano deployment

The final manuscript evaluates HODB on an NVIDIA Jetson Orin Nano 8 GB at
640 × 640 and batch size 1. This guide distinguishes pure inference, serial
end-to-end latency and steady-state pipelined throughput.

## Reported measurements

| Precision / power mode | mAP@50 | Pure inference | Serial end-to-end | Serial FPS | Pipelined FPS |
| :-- | --: | --: | --: | --: | --: |
| FP32 | 94.0 | 47.6 ms | 67.6 ms | 14.8 | 18 |
| FP16, 15 W | 93.7 | 23.3 ms | 43.3 ms | 23.1 | 30 |
| **INT8, 15 W** | **93.1** | **15.6 ms** | **35.6 ms** | **28.1** | **42** |
| INT8, custom 10 W | 93.1 | 19.6 ms | 39.6 ms | 25.3 | 36 |
| INT8, 7 W | 93.1 | 26.3 ms | 46.3 ms | 21.6 | 27 |

The latency definitions are:

- **Pure inference:** TensorRT engine execution only.
- **Serial end-to-end:** capture, preprocessing, inference, postprocessing and
  I/O executed sequentially for one frame.
- **Pipelined throughput:** steady-state output rate when those stages overlap.

Consequently, 42 FPS is not `1000 / 35.6`; the former is pipelined throughput
and the latter is serial latency. For INT8 at 15 W, the 42 FPS output rate
corresponds to a 23.8 ms inter-frame completion interval.

The reported serial budget is capture (12 ms), preprocessing (3 ms), GPU
inference, postprocessing (4 ms) and I/O (1 ms). At INT8 and 15 W this gives
12 + 3 + 15.6 + 4 + 1 = 35.6 ms per frame when the stages run sequentially.

## Export

```bash
python tools/export.py \
  --model runs/train/exp/weights/best.pt \
  --format onnx \
  --opset 17
```

Use the deterministic OOM inference path: descriptor means are used directly,
without variational sampling or KL computation.

## TensorRT engine

FP16 export can be built with `trtexec` once every operator is supported:

```bash
trtexec \
  --onnx=yolo11-HODB.onnx \
  --saveEngine=yolo11-HODB.fp16.engine \
  --fp16
```

INT8 additionally requires the original calibration set and preprocessing:

```bash
trtexec \
  --onnx=yolo11-HODB.onnx \
  --saveEngine=yolo11-HODB.int8.engine \
  --int8 \
  --calib=calib_cache.bin
```

C2PSA-OEA uses a descriptor-conditioned kernel bias. INT8 deployment therefore
requires a compatible TensorRT plugin and a calibration cache generated with
the preprocessing pipeline described above.

## Pure-inference benchmark

On the Jetson:

```bash
sudo nvpmodel -m 0
sudo jetson_clocks

python tools/benchmark.py \
  --engine yolo11-HODB.int8.engine \
  --imgsz 640 \
  --warmup 100 \
  --iters 500
```

`tools/benchmark.py` reports pure inference only. It does not simulate camera
capture, preprocessing/postprocessing overlap, logging or actuator
communication, so its output must not be labelled serial end-to-end latency or
pipelined throughput.

## Reproducing the serial and pipelined measurements

Use the same:

1. Orin Nano power mode and locked clocks;
2. TensorRT engine, plugin and calibration set;
3. camera input format and resolution;
4. resize, normalisation and memory-transfer path;
5. decoding, NMS and output serialisation;
6. 100 warm-up iterations and 500 measured frames.

For the serial measurement, timestamp the entire per-frame sequence. For the
pipelined measurement, run capture, preprocessing, GPU inference,
postprocessing and I/O in bounded producer/consumer stages, then report
completed outputs divided by steady-state wall time. Retain the per-frame
timing log, power-mode configuration, JetPack/TensorRT versions and engine
checksum.

## Power statement

The reported INT8 15 W run had an average measured draw of approximately
10.8 W. At that average, an eight-hour shift consumes about 86 Wh:

```text
10.8 W × 8 h = 86.4 Wh.
```

This is an energy estimate from measured average power, not the nominal
`nvpmodel` ceiling.
