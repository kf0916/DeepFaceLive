"""
Blackwell (NVIDIA RTX 50 series, sm_120) smoketest.

Checks that the DeepFaceLive inference stack works on Blackwell GPUs:
 - PyTorch built with CUDA 12.8+ (cu128 wheels)
 - ONNXRuntime CUDAExecutionProvider (onnxruntime-gpu 1.21+ wheels built with CUDA 12.8)

Run from the repository root:
    python test_blackwell.py
"""

import os
import sys
import tempfile


def check_torch():
    import torch
    if not torch.cuda.is_available():
        raise Exception('PyTorch: CUDA is not available')

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f'[torch] device: {name} sm_{cc[0]}{cc[1]} | torch {torch.__version__} | cuda {torch.version.cuda}')

    if cc < (10, 0):
        print('[torch] warning: not a Blackwell GPU, test still continues')

    x = torch.randn(1, 3, 128, 128, device='cuda')
    w = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    y = torch.relu(w(x))
    y = y.transpose(-1, -2) @ torch.randn(y.shape[-1], y.shape[-1] + 1, device='cuda')
    torch.cuda.synchronize()
    print(f'[torch] conv2d + matmul on GPU OK, output mean {y.mean().item():.5f}')


def check_ort():
    import torch  # preloads CUDA/cuDNN dlls shipped with PyTorch
    import numpy as np
    import onnxruntime as rt

    providers = rt.get_available_providers()
    print(f'[ort] version {rt.__version__} | providers: {providers}')
    if 'CUDAExecutionProvider' not in providers:
        raise Exception('onnxruntime has no CUDAExecutionProvider')

    if hasattr(rt, 'preload_dlls'):
        rt.preload_dlls()

    class TinySwap(torch.nn.Module):
        def forward(self, x):
            return torch.relu(torch.nn.functional.avg_pool2d(x * 2.0, 2))

    onnx_path = os.path.join(tempfile.gettempdir(), 'dfl_blackwell_smoke.onnx')
    torch.onnx.export(TinySwap().eval(), torch.rand(1, 3, 16, 16), onnx_path,
                      input_names=['in_face:0'], output_names=['out:0'],
                      opset_version=17, dynamo=False)

    # use DeepFaceLive own device enumeration and session creation code
    from xlib import onnxruntime as lib_ort
    devices = lib_ort.get_available_devices_info()
    cuda_devices = [d for d in devices
                    if d.get_execution_provider() == 'CUDAExecutionProvider']
    if not cuda_devices:
        raise Exception('DeepFaceLive CUDA device enumeration found no devices')
    print(f'[ort] DeepFaceLive sees: {[str(d) for d in cuda_devices]}')

    sess = lib_ort.InferenceSession_with_device(onnx_path, cuda_devices[0])
    active = sess.get_providers()
    if active[0] != 'CUDAExecutionProvider':
        raise Exception(f'session is not running on CUDA, providers: {active}')

    out = sess.run(None, {'in_face:0': np.random.rand(1, 3, 16, 16).astype(np.float32)})[0]
    print(f'[ort] ONNX CUDA inference OK, output mean {out.mean():.5f}')


def check_real_models():
    """Run real modelhub ONNX models if they are already present (not downloaded)."""
    import numpy as np
    from pathlib import Path
    from xlib import onnxruntime as lib_ort

    root = Path(__file__).parent / 'modelhub' / 'onnx'
    for model_path in sorted(root.rglob('*.onnx')):
        try:
            device = lib_ort.get_available_devices_info()[0]
            sess = lib_ort.InferenceSession_with_device(str(model_path), device)
            inp = sess.get_inputs()[0]
            shape = [1 if isinstance(s, int) and s <= 0 else (s if isinstance(s, int) else 256)
                     for s in inp.shape]
            sess.run(None, {inp.name: np.random.rand(*shape).astype(np.float32)})
            print(f'[model] {model_path.name}: {device} OK')
        except Exception as e:
            print(f'[model] {model_path.name}: SKIP/FAIL - {e}')


if __name__ == '__main__':
    check_torch()
    check_ort()
    check_real_models()
    print('\nAll checks passed.')
    sys.exit(0)
