# Installation guide

This document covers detailed installation instructions for YOLO11-HODB on workstation (training) and embedded (deployment) targets.

## Table of contents

- [System requirements](#system-requirements)
- [Standard install (workstation)](#standard-install-workstation)
- [GPU driver / CUDA matrix](#gpu-driver--cuda-matrix)
- [Verifying the install](#verifying-the-install)
- [Common installation issues](#common-installation-issues)
- [Jetson Orin Nano host setup](#jetson-orin-nano-host-setup)
- [Docker (optional)](#docker-optional)

## System requirements

| Requirement       | Minimum                       | Recommended                  |
| :---------------- | :---------------------------- | :--------------------------- |
| OS                | Ubuntu 20.04 / Win 10 / macOS | Ubuntu 22.04                 |
| Python            | 3.10                          | 3.11                         |
| PyTorch           | 2.1                           | 2.3                          |
| CUDA              | 11.8                          | 12.1                         |
| GPU memory        | 8 GB                          | 24 GB (RTX 4090)             |
| System RAM        | 16 GB                         | 32 GB                        |
| Disk              | 20 GB                         | 100 GB (including datasets)  |

The paper's training was conducted on a single NVIDIA RTX 4090 (24 GB) with Python 3.10 and PyTorch 2.1; one full 150-epoch run takes ≈ 14 GPU·h.

## Standard install (workstation)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_GITHUB_USER/YOLO11-HODB.git
cd YOLO11-HODB

# 2. (Recommended) create an isolated environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install PyTorch with the right CUDA build (see matrix below)
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121

# 4. Install the rest of the requirements
pip install -r requirements.txt

# 5. Editable install of the hodb package itself
pip install -e .

# 6. Confirm the package is importable
python -c "import hodb; print(hodb.__version__)"
```

### Editable vs. site-packages install

`pip install -e .` makes any change inside the `hodb/` source tree take effect immediately without reinstalling. Use it for development. If you only consume the library, drop `-e`.

## GPU driver / CUDA matrix

Pick the row matching your driver, then use the corresponding PyTorch index URL.

| CUDA toolkit     | Minimum NVIDIA driver | PyTorch index URL                                           |
| :--------------- | :-------------------- | :---------------------------------------------------------- |
| CUDA 11.8        | 520.61 (Linux) / 522.06 (Windows) | `https://download.pytorch.org/whl/cu118`              |
| CUDA 12.1        | 530.30 (Linux) / 531.14 (Windows) | `https://download.pytorch.org/whl/cu121`              |
| CUDA 12.4        | 550.54 (Linux) / 551.61 (Windows) | `https://download.pytorch.org/whl/cu124`              |
| CPU only         | —                                 | `https://download.pytorch.org/whl/cpu`                |

Check your driver with `nvidia-smi`. Driver versions newer than the row's minimum work too.

## Verifying the install

A pytest-based smoke test exercises every module on dummy inputs and checks the algebraic identity `P_A + P_B + P_C = 1`:

```bash
python -m pytest tests/                         # runs the smoke test (CPU is fine)
```

Expected output: `8 passed`.

For a quick CUDA check independent of the package:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

## Common installation issues

### `ModuleNotFoundError: No module named 'ultralytics'`

`ultralytics` is in `requirements.txt`; if you skipped step 4, install it directly:

```bash
pip install "ultralytics>=8.3.0"
```

### `parse_model` raises on `C3k2_WaveFADC_OP` (or another HODB layer)

`parse_model` resolves layer-type strings against the `ultralytics.nn.tasks` namespace. You must inject the HODB classes before building the model:

```python
from hodb import register_hodb_modules
register_hodb_modules()

# now safe to build from cfg/yolo11-HODB.yaml
from ultralytics import YOLO
model = YOLO('cfg/yolo11-HODB.yaml')
```

All `tools/*.py` entry points already call `register_hodb_modules()` at import time, so you only hit this if you bypass them.

### CUDA out-of-memory during training

- Lower `--batch` (try 16 or 8); HODB adds ≈ 0.5 M parameters and ≈ 1.2 GFLOPs over YOLOv11n, so memory pressure is close to the YOLOv11n baseline.
- Disable MixUp (`--mixup 0` if your trainer exposes it) to reduce the augmentation pipeline footprint.
- Use FP16 mixed precision (set inside the Ultralytics trainer via the `amp=True` argument).

### `RuntimeError: NaN in KL loss` near epoch 1

This usually means the `logvar` heads of OOM have wandered to large positive values. The OOM module clamps `logvar` to `[-4, 2]` and bias-inits at `-2`; if you forked the module, restore those guards. The KL annealing schedule (warm-up = 10 epochs) is also required — without it, `λ_KL = 0.01` from epoch 0 can destabilise the early variational fit.

## Jetson Orin Nano host setup

For deployment only — you do **not** need to install the training stack on the Orin Nano.

### Required NVIDIA JetPack

| JetPack | L4T    | CUDA  | cuDNN | TensorRT | Python |
| :------ | :----- | :---- | :---- | :------- | :----- |
| 5.1.2   | 35.4.1 | 11.4  | 8.6   | 8.5      | 3.8    |
| 6.0     | 36.3   | 12.2  | 8.9   | 8.6      | 3.10   |

The paper used JetPack 5.1.x; JetPack 6.0 is recommended for fresher TensorRT versions.

### Pre-flight on the Orin Nano

```bash
# Maximum-performance mode (run as root)
sudo nvpmodel -m 0          # 15 W
sudo jetson_clocks           # lock clocks at maximum
tegrastats                   # live readout, Ctrl-C to exit
```

For the 7 W / 10 W comparisons in the paper, switch with `sudo nvpmodel -m <id>` (the IDs are listed in `/etc/nvpmodel.conf`).

### Python deps on the Jetson

Only the inference utilities are needed; you do not need PyTorch's full training stack:

```bash
# Inside the Jetson host (or in a venv on it)
pip install numpy pycuda
# TensorRT and tensorrt-python are pre-installed by JetPack — verify:
python -c "import tensorrt as trt; print(trt.__version__)"
```

Then copy the engine you built on the workstation (or build it on the Jetson itself with `trtexec`) and run `tools/benchmark.py --engine path/to/engine`.

See [`docs/DEPLOYMENT.md`](DEPLOYMENT.md) for the full ONNX → TensorRT → INT8 deployment recipe.

## Docker (optional)

A minimal Dockerfile reproducing the training environment:

```dockerfile
# docker/Dockerfile
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

WORKDIR /workspace
COPY . /workspace/

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 git && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e .

CMD ["python", "tools/train.py", "--help"]
```

```bash
docker build -t yolo11-hodb:1.0.0 -f docker/Dockerfile .
docker run --gpus all -it --rm \
    -v $(pwd):/workspace \
    -v /path/to/datasets:/datasets \
    yolo11-hodb:1.0.0
```

The Dockerfile is provided as a convenience template; you may need to adjust the CUDA tag to match your host driver.

---

If you hit an installation problem not listed above, please open an [issue](https://github.com/YOUR_GITHUB_USER/YOLO11-HODB/issues) with your OS, GPU, driver and CUDA versions, and the full pip output.
