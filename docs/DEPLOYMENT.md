# Edge deployment guide — Jetson Orin Nano

This document describes the end-to-end deployment of YOLO11-HODB on the NVIDIA Jetson Orin Nano 8 GB, the embedded platform reported in Section 4.6 of the paper.

## Table of contents

- [Target platform](#target-platform)
- [Deployment pipeline overview](#deployment-pipeline-overview)
- [Step 1 — Export to ONNX](#step-1--export-to-onnx)
- [Step 2 — Build the TensorRT engine](#step-2--build-the-tensorrt-engine)
- [Step 3 — Benchmark](#step-3--benchmark)
- [Latency conventions](#latency-conventions)
- [Power-mode comparison](#power-mode-comparison)
- [System integration notes](#system-integration-notes)
- [Caveats and limitations](#caveats-and-limitations)

## Target platform

| Component       | Specification                              |
| :-------------- | :----------------------------------------- |
| Module          | NVIDIA Jetson Orin Nano 8 GB               |
| AI performance  | 40 TOPS INT8 / 20 TFLOPS FP16              |
| Power modes     | 7 W / 10 W / 15 W                          |
| JetPack         | 5.1.x or 6.0 (CUDA 11.4+, TensorRT 8.5+)   |
| OS              | Ubuntu 20.04 (JetPack 5) / 22.04 (JP 6)    |

The platform has emerged as the mainstream choice for orchard-robot vision modules because of its small form factor (≈ 100 mm × 80 mm), passive cooling option, and operating voltage compatibility with vehicle 12 V power.

## Deployment pipeline overview

```
            workstation                     Jetson Orin Nano
   ┌───────────────────────────┐     ┌───────────────────────────┐
   │  trained .pt checkpoint   │     │                           │
   │            │              │     │                           │
   │   ONNX export (opset 17)  │     │                           │
   │            │              │     │     trtexec / Python API  │
   │   yolo11-HODB.onnx ───────┼────►├─► TensorRT engine build   │
   │                           │     │            │              │
   │                           │     │   INT8 entropy calibration│
   │                           │     │   (200 training images)   │
   │                           │     │            │              │
   │                           │     │   yolo11-HODB.int8.engine │
   │                           │     │            │              │
   │                           │     │     end-to-end pipeline   │
   │                           │     │   capture → pre → inf →   │
   │                           │     │   post → I/O              │
   └───────────────────────────┘     └───────────────────────────┘
```

## Step 1 — Export to ONNX

On the workstation that holds the trained checkpoint:

```bash
python tools/export.py \
    --model runs/train/yolo11_hodb_seed42/weights/best.pt \
    --format onnx \
    --opset 17 \
    --imgsz 640 \
    --batch 1 \
    --simplify
```

The defaults (`--opset 17`, `--simplify`) match the paper. Use **static** shapes (`--batch 1`, no `--dynamic`) for TensorRT INT8 because the entropy calibrator expects a fixed input shape.

### Handling the variational sampling

The OOM module performs `z = μ + σ·ε` at training time. **At inference, `model.eval()` switches OOM to deterministic mode** — only `μ` is forwarded, no random draw. This is essential for export, since the random sampler is not in the standard ONNX operator set. No special action is required; just ensure the checkpoint is loaded into `eval()` mode (the `export.py` script does this).

### Handling the kernel bias in C2PSA-OEA

The non-negative-kernel attention bias in C2PSA-OEA decomposes into operations that ONNX opset 17 supports (matmul, softplus, exp, mul, add). The `tools/export.py` flow lowers it cleanly. If you encounter a missing op, set `--opset 18` or higher.

## Step 2 — Build the TensorRT engine

Copy `yolo11-HODB.onnx` to the Orin Nano, then run **on the device**:

### FP16

```bash
trtexec \
    --onnx=yolo11-HODB.onnx \
    --saveEngine=yolo11-HODB.fp16.engine \
    --fp16 \
    --workspace=2048
```

### INT8 with entropy calibration

INT8 calibration needs a representative subset of training images. We use **200 images randomly sampled from the training set** (paper Section 4.6.1):

```bash
# Pre-process 200 calibration images into a directory of raw .bin tensors
python tools/prepare_calibration.py \
    --images /path/to/train/images \
    --n 200 \
    --imgsz 640 \
    --out /tmp/calib_bin/

# Build the INT8 engine
trtexec \
    --onnx=yolo11-HODB.onnx \
    --saveEngine=yolo11-HODB.int8.engine \
    --int8 \
    --calib=calib_cache.bin \
    --workspace=2048
```

> Note: `tools/prepare_calibration.py` is not shipped — the script is straightforward (resize → mean-std normalise → save as float32 binary). The README leaves this as a placeholder because the calibration set you use is dataset-dependent.

The accuracy cost of FP32 → FP16 → INT8 from the paper:

| Precision  | mAP@50 (KPR-3 test) | Drop vs. FP32 |
| :--------- | :-----------------: | :-----------: |
| FP32       | 94.0                | —             |
| FP16       | 93.7                | −0.3          |
| **INT8**   | **93.1**            | **−0.9**      |

The 0.9-point INT8 drop concentrates on samples near the A/B boundary and **has no substantive effect on the binary picking decision** (A/B → pick, C → leave).

## Step 3 — Benchmark

```bash
python tools/benchmark.py \
    --engine yolo11-HODB.int8.engine \
    --imgsz 640 \
    --warmup 50 \
    --iters 500
```

Set the power mode beforehand:

```bash
sudo nvpmodel -m 0          # 15 W mode (the paper's primary measurement)
sudo jetson_clocks           # lock clocks at maximum
```

For the 7 W / 10 W comparisons, switch with `sudo nvpmodel -m <id>` (IDs in `/etc/nvpmodel.conf`).

## Latency conventions

The paper reports three distinct latency measures separately. They are **not** interchangeable.

| Measure                       | Definition                                                            |
| :---------------------------- | :-------------------------------------------------------------------- |
| **Pure inference latency**    | GPU forward time alone                                                |
| **End-to-end single-frame**   | capture + pre-processing + inference + post-processing + I/O, **serial** |
| **End-to-end pipelined**      | steady-state rate when the five stages run in parallel across CPU and GPU |

For an orchard-robot integrator, **end-to-end pipelined throughput** is the relevant figure: the camera feeds the next frame into the capture stage while the GPU is still computing the current frame. Vision-system studies of picking robots report a 25 FPS visual-perception threshold to match the 200–500 ms action cycle of robotic arms.

### Single-frame latency breakdown at INT8, 15 W (paper Table 10)

| Stage           | Time |
| :-------------- | :--: |
| Capture         | 12 ms |
| Pre-processing  | 3 ms  |
| Inference       | 8 ms  |
| Post-processing | 4 ms  |
| I/O             | 1 ms  |
| **Total**       | **28 ms** |

The 28 ms single-frame latency falls well below the 300–500 ms robotic-arm grasping cycle, so the model can be embedded into existing arm-mounted vision modules without dedicated acceleration hardware.

## Power-mode comparison

From paper Table 10 and Appendix A.7:

| Precision / power | mAP@50 | Pure FPS | E2E Single FPS | E2E Pipelined FPS |
| :---------------- | :----: | :------: | :------------: | :---------------: |
| FP32 (reference)  | 94.0   | 21       | 14             | 18                |
| FP16, 15 W        | 93.7   | 43       | 23             | 30                |
| **INT8, 15 W**    | 93.1   | **64**   | **35**         | **42**            |
| INT8, 10 W        | 93.1   | 51       | 30             | 36                |
| INT8, 7 W         | 93.1   | 38       | 22             | 27                |

The **15 W INT8 configuration is the recommended operating point** for picking robots: it sustains 42 FPS pipelined (well above the 25 FPS threshold), draws ≈ 10.8 W instantaneous power, and consumes ≈ 86 Wh over an 8-hour workday — easily supplied from an orchard-vehicle's auxiliary 12 V outlet.

The 7 W mode is suitable for battery-powered surveys where throughput is not constrained.

## System integration notes

### Camera stack

A USB3 or MIPI-CSI 1080p RGB camera at 30 FPS suffices. The 12 ms capture time in Table 10 includes USB DMA transfer; a CSI camera with DMA-mapped buffers can typically halve this.

### Concurrent ROS / multiple consumers

If the model output drives multiple downstream consumers (motion planner, telemetry, logger), publish the post-processed detections on a ROS topic and let consumers subscribe asynchronously. The pipelined throughput is already accounted for in the 42 FPS figure; do not assume any extra serial cost for ROS message-passing on the same machine.

### Continuous-operation thermal behaviour

We observed no thermal throttling at 15 W with the official passive heatsink in a 25 °C ambient environment over 8-hour continuous runs. In an enclosed orchard-vehicle housing where ambient may reach 45 °C, consider:

- A small active fan (≈ 0.5 W draw) on the heatsink.
- Switching to 10 W mode (36 FPS pipelined, still above threshold) during midday peaks.

## Caveats and limitations

- **TensorRT operator coverage.** We have validated TensorRT 8.5 (JetPack 5.1.2) and 8.6 (JetPack 6.0). On older JetPacks (TensorRT < 8.4), some `GroupNorm` decompositions in the engine fail; upgrade JetPack rather than working around.
- **Custom plugin for C2PSA-OEA.** In the paper, the kernel-bias computation in C2PSA-OEA is implemented as a custom TensorRT plugin for marginal latency gains. The default ONNX export uses pure-operator decomposition that works without the plugin; expect a 5–8 % latency penalty relative to the paper's exact numbers. If you need the plugin, contact the authors.
- **OOM stochastic mode is training-only.** Setting the exported model to a "stochastic" inference mode is unsupported. The variational sampling exists only to regularise training; the deployed model is fully deterministic.
- **Calibration set drift.** INT8 calibration with the *training* set assumes the deployment distribution matches the training distribution. For the 12-month cross-season scenario in the paper, re-calibrating on a small sample of new-season images (50–100 suffices) recovers most of the 0.9-point INT8 gap.

---

For questions about deployment, please open a [GitHub issue](https://github.com/YOUR_GITHUB_USER/YOLO11-HODB/issues) with your JetPack version, the exact `trtexec` log, and the output of `python tools/benchmark.py`.
