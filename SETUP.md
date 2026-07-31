# Setup Guide

Getting `sorter.py` running on GPU. Budget ~10 minutes, most of it downloading
CUDA wheels (~1.2 GB) and the face model (~275 MB).

## Requirements

| | |
|---|---|
| GPU | NVIDIA, CUDA 13 capable driver. Verified on RTX 4070 Laptop (12 GB), driver 610.43.02 |
| Python | 3.12 |
| Disk | ~4 GB for the venv, plus room for sorted output |
| OS | Linux (paths below are Linux; the code itself is cross-platform) |

A GPU is not strictly required — see [CPU-only](#cpu-only) — but it is the point
of this script. Extraction runs at ~5.4 images/sec on the RTX 4070 for 27 MP
photos; CPU is roughly an order of magnitude slower.

## Install

```bash
cd ~/Development/photo-sorter
python3 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install -r requirements.txt
```

That's it if `requirements.txt` is present. To build the environment from
scratch instead, **order matters** — see the next section for why.

```bash
.venv/bin/pip install insightface scikit-learn opencv-python numpy tqdm
.venv/bin/pip uninstall -y onnxruntime
.venv/bin/pip install "onnxruntime-gpu[cuda,cudnn]"
```

## Why the install order matters

Two things will silently drop you onto the CPU if you get them wrong. Both are
silent — you get a warning on stderr and a correct-looking result that took 10×
longer.

**1. `insightface` pulls in CPU `onnxruntime` as a dependency.** Both
`onnxruntime` and `onnxruntime-gpu` install into the same `onnxruntime/`
package directory, so whichever lands last wins. Install `insightface` first,
then remove `onnxruntime` and install `onnxruntime-gpu`.

**2. The CUDA libraries need to be preloaded.** `onnxruntime-gpu[cuda,cudnn]`
installs the NVIDIA wheels into `site-packages/nvidia/cu13/lib/`, which is not
on the dynamic loader's search path. Without help you get:

```
Failed to load library libonnxruntime_providers_cuda.so with error:
libcublasLt.so.13: cannot open shared object file: No such file or directory
```

`sorter.py` already handles this by calling `ort.preload_dlls()` at import time.
If you write your own script against this venv, you need that call too, before
creating any `InferenceSession`.

## Verify the GPU is actually being used

```bash
.venv/bin/python -c "
import onnxruntime as ort; ort.preload_dlls()
print(ort.get_available_providers())
"
```

You want `CUDAExecutionProvider` in that list. But being *listed* is not the same
as being *loadable* — the list reflects how onnxruntime was compiled, not whether
the CUDA libraries can be found at runtime. The real test is to run the sorter
and watch its startup output for:

```
Applied providers: ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

If you see only `CPUExecutionProvider`, one of the two problems above applies.

## First run

The face model (`buffalo_l`, ~275 MB) downloads automatically on first use to
`~/.insightface/models/buffalo_l/`. It is cached there permanently and shared
across projects — it is not inside the venv, so deleting `.venv` does not force
a re-download.

Five ONNX models get loaded: detection, recognition, gender/age, and two
landmark models. Only detection and recognition are used by this script.

## CPU-only

If you have no NVIDIA GPU, swap the runtime:

```bash
.venv/bin/pip uninstall -y onnxruntime-gpu
.venv/bin/pip install onnxruntime
```

`ort.preload_dlls()` is harmless on the CPU build, so `sorter.py` needs no edit.
Expect extraction to be substantially slower; the embedding cache
(see [USAGE.md](USAGE.md#the-embedding-cache)) makes this a one-time cost.

## Troubleshooting

**`Applied providers` shows only CPU** — see [why the install order
matters](#why-the-install-order-matters). Check `.venv/bin/pip list | grep
onnxruntime`; if plain `onnxruntime` appears, uninstall it and reinstall
`onnxruntime-gpu`.

**`libcublasLt.so.13: cannot open shared object file`** — the CUDA extras are
missing or not preloaded. Run `.venv/bin/pip install
"onnxruntime-gpu[cuda,cudnn]"` and confirm `ort.preload_dlls()` runs before any
session is created.

**`Require cuDNN 9.* and CUDA 13.*`** — your `onnxruntime-gpu` version expects a
different CUDA generation than the wheels you have. Match them, or pin
`onnxruntime-gpu==1.28.0`, which is what the pinned `requirements.txt` uses.

**Model download fails** — it comes from GitHub releases. Retry, or fetch
`buffalo_l.zip` manually and unzip into `~/.insightface/models/buffalo_l/`.

**`FutureWarning: estimate is deprecated`** — harmless. It comes from
`insightface` calling an older scikit-image API and does not affect results.
