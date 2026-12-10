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

- `xlib/onnxruntime/InferenceSession.py` — call `rt.preload_dlls()` before creating
  CUDA sessions (ORT >= 1.19 no longer preloads CUDA/DNN DLLs automatically).
- `xlib/qtpatched/QFaceDetector.py` — `np.int` -> `np.int32` (removed in numpy 1.24+).
- `torch.load(..., weights_only=True)` where required by torch >= 2.6 default.
- `test_blackwell.py` — standalone smoke test for Blackwell GPUs.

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
python build\windows\WindowsBuilder.py run --cuda-device 0 --commit-id dev

# quick GPU sanity check
python test_blackwell.py
```
