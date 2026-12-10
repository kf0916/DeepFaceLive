# NVIDIA Blackwell (RTX 50 series) support

This fork makes [iperov/DeepFaceLive](https://github.com/iperov/DeepFaceLive) (archived 2024-11-13)
work on **NVIDIA Blackwell GPUs** (GeForce RTX 50 series, compute capability **sm_120**),
verified on a **RTX 5070 Ti**.

## The problem

The original pinned dependencies predate Blackwell:

| Package | Original pin | Max GPU arch |
|---|---|---|
| `torch` | 1.13.1+cu117 | sm_86 (Ampere) |
| `onnxruntime-gpu` | 1.15.1 (CUDA 11.8) | sm_89 (Ada) |

On sm_120 GPUs CUDA kernels simply don't exist in these builds, so DeepFaceLive
falls back to CPU / DirectML or crashes. Blackwell requires **CUDA 12.8+** builds.

## The fix

Dependency upgrades in `build/windows/WindowsBuilder.py` (and matching runtime):

| Package | New version | Notes |
|---|---|---|
| Python (embedded) | 3.11.9 | was 3.10.x |
| `torch` | 2.7.1+cu128 | sm_120 kernels |
| `torchvision` | 0.22.1 | |
| `onnxruntime-gpu` | 1.26.0 | CUDA 12.8 build |
| `onnxruntime-directml` | 1.24.4 | |
| `numpy` | 1.26.4 | |
| `protobuf` | 4.25.3 | |
| `onnx` | 1.16.2 | |
| `opencv-python` | 4.10.0.84 | |

Code changes:

- `xlib/onnxruntime/InferenceSession.py` — call `rt.preload_dlls(directory=...)` before creating
  CUDA sessions (ORT >= 1.19 no longer preloads CUDA/DNN DLLs automatically; the bare call only
  searches the onnxruntime/torch package dirs, so the standalone package points it at
  `_internal\CUDA\bin` via `CUDA_BIN_PATH` set by `setenv.bat`).
- `xlib/mp/csw/Number.py` — `isinstance(number, (int, np.int, ...))` raised
  `module 'numpy' has no attribute 'int'` in **every** backend worker's `on_start` under numpy 1.24+.
- `xlib/qt/widgets/QXFixedLayeredImages.py` / `apps/DeepFaceLive/ui/widgets/QSliderCSWNumber.py` —
  pass `int` where PyQt6 requires it (PyQt6 rejects floats for C++ `int` parameters, PyQt5 allowed it:
  `QRect` float args in paintEvent, `QSlider.setValue` float args).
- `xlib/qtpatched/QFaceDetector.py` — `np.int` -> `np.int32` (removed in numpy 1.24+).
- `from collections import Iterable` -> `from collections.abc import Iterable` in 9 modules
  (`collections.Iterable` was removed in Python 3.10).
- `torch.load(..., weights_only=True)` where required by torch >= 2.6 default.
- `test_blackwell.py` — standalone smoke test for Blackwell GPUs.

Packaging notes (`WindowsBuilder.py`):

- torch must be installed with `--index-url https://download.pytorch.org/whl/cu128`;
  with only `-f` (find-links) pip silently picks the **CPU-only** PyPI wheel on Windows.
- The embedded MSVC runtime (`msvc.zip`, msvcp140 14.13) is refreshed from
  `C:\Windows\System32` after package install: onnxruntime-gpu 1.26 will not import
  with the old runtime ("DLL load failed while importing onnxruntime_pybind11_state").

`.dfm` model files are plain ONNX models (no custom ops), so they work unchanged
with the newer ONNX Runtime.

## Verified results (RTX 5070 Ti, sm_120)

`test_blackwell.py` and a DFM inference test pass on CUDA:

```
torch conv2d / matmul           OK (sm_120)
ONNX Runtime 1.26 CUDA EP       OK
CenterFace / S3FD / YoloV5Face  OK
FaceMesh / InsightFace2D106     OK
DFM Keanu_Reeves_320            OK - 15.3 ms/frame (~65 fps)
```

## Usage

```
# rebuild the standalone package for Blackwell
python build\windows\WindowsBuilder.py --build-type dfl-windows ^
       --release-dir Builds\DeepFaceLive_NVIDIA --cache-dir _cache --backend cuda

# quick GPU sanity check
python test_blackwell.py
```
