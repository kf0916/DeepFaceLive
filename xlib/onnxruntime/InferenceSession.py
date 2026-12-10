import os
import onnx
import onnxruntime as rt
from io import BytesIO
from .device import ORTDeviceInfo


def InferenceSession_with_device(onnx_model_or_path, device_info : ORTDeviceInfo):
    """
    Construct onnxruntime.InferenceSession with this Device.

     device_info     ORTDeviceInfo

    can raise Exception
    """

    if isinstance(onnx_model_or_path, onnx.ModelProto):
        b = BytesIO()
        onnx.save(onnx_model_or_path, b)
        onnx_model_or_path = b.getvalue()

    device_ep = device_info.get_execution_provider()
    if device_ep not in rt.get_available_providers():
        raise Exception(f'{device_ep} is not avaiable in onnxruntime')

    if device_ep == 'CUDAExecutionProvider':
        # onnxruntime-gpu 1.21+ provides preload_dlls that loads CUDA / cuDNN dlls
        # shipped with PyTorch (CUDA 12.8 builds are required for Blackwell sm_120 GPUs).
        # preload_dlls() without 'directory' only searches the onnxruntime and torch
        # package dirs, so point it to the bundled CUDA bin dir when available
        # (setenv.bat sets CUDA_BIN_PATH / CUDA_PATH in the standalone package).
        preload_dlls = getattr(rt, 'preload_dlls', None)
        if preload_dlls is not None:
            cuda_dirs = [os.environ.get('CUDA_BIN_PATH')]
            cuda_path = os.environ.get('CUDA_PATH')
            if cuda_path:
                cuda_dirs.append(os.path.join(cuda_path, 'bin'))
            for cuda_dir in cuda_dirs:
                if cuda_dir and os.path.isdir(cuda_dir):
                    try:
                        preload_dlls(directory=cuda_dir)
                        break
                    except Exception:
                        pass
            else:
                try:
                    preload_dlls()
                except Exception:
                    pass

    ep_flags = {}
    if device_ep in ['CUDAExecutionProvider','DmlExecutionProvider']:
        ep_flags['device_id'] = device_info.get_index()

    sess_options = rt.SessionOptions()
    sess_options.log_severity_level = 4
    sess_options.log_verbosity_level = -1
    if device_ep == 'DmlExecutionProvider':
        sess_options.enable_mem_pattern = False
    sess = rt.InferenceSession(onnx_model_or_path, providers=[ (device_ep, ep_flags) ], sess_options=sess_options)
    return sess
