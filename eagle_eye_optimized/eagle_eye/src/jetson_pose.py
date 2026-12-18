"""Single-worker RTMO-S inference on TensorRT 8.5 plus the original ONNX decoder."""
import ctypes as ct
import hashlib
import json
from math import prod

import numpy as np
import onnxruntime as ort

# Keep model execution local, including on machines with telemetry enabled.
ort.disable_telemetry_events()


class PoseSession:
    def __init__(self, folder, resources):
        import tensorrt as trt
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.decoder = ort.InferenceSession(str(folder / "pose-decode.onnx"), opts,
                                             providers=["CPUExecutionProvider"])
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine((folder / "pose-conv.engine").read_bytes())
        if self.engine is None:
            raise RuntimeError("Rebuild the RTMO-S engine on the target Jetson")
        self.context = self.engine.create_execution_context()
        self.cuda = cuda = ct.CDLL("libcudart.so.11.0")
        ptr = ct.c_void_p
        cuda.cudaMalloc.argtypes = cuda.cudaMallocHost.argtypes = [ct.POINTER(ptr), ct.c_size_t]
        cuda.cudaFree.argtypes = cuda.cudaFreeHost.argtypes = [ptr]
        cuda.cudaStreamCreateWithFlags.argtypes = [ct.POINTER(ptr), ct.c_uint]
        cuda.cudaStreamSynchronize.argtypes = cuda.cudaStreamDestroy.argtypes = [ptr]
        cuda.cudaMemcpyAsync.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int, ptr]
        self.stream = ptr()
        self.check(cuda.cudaStreamCreateWithFlags(ct.byref(self.stream), 1))
        resources.callback(cuda.cudaStreamDestroy, self.stream)
        self.bindings = []
        self.outputs = {}
        expected = {v.name: tuple(v.shape) for v in self.decoder.get_inputs()}
        for index in range(self.engine.num_bindings):
            shape = tuple(self.context.get_binding_shape(index))
            name = self.engine.get_binding_name(index)
            is_input = self.engine.binding_is_input(index)
            required = (1, 3, 640, 640) if is_input else expected.pop(name)
            if shape != required or self.engine.get_binding_dtype(index) != trt.float32:
                raise ValueError(f"Unexpected RTMO-S binding {name} {shape}")
            host, device = ptr(), ptr()
            array = ct.c_float * prod(shape)
            self.check(cuda.cudaMallocHost(ct.byref(host), ct.sizeof(array)))
            resources.callback(cuda.cudaFreeHost, host)
            self.check(cuda.cudaMalloc(ct.byref(device), ct.sizeof(array)))
            resources.callback(cuda.cudaFree, device)
            self.bindings.append(device.value)
            view = np.ctypeslib.as_array(array.from_address(host.value)).reshape(shape)
            if is_input:
                self.input, self.device_input = view, device
            else:
                self.outputs[name] = (view, device)
        if expected or len(self.bindings) != 1 + len(self.outputs):
            raise ValueError("RTMO-S decoder does not match engine")
        resources.callback(cuda.cudaStreamSynchronize, self.stream)

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"RTMO-S CUDA call failed with status {status}")

    def run(self, names, inputs):
        if inputs["input"] is not self.input:
            np.copyto(self.input, inputs["input"])
        copy = self.cuda.cudaMemcpyAsync
        self.check(copy(self.device_input, self.input.ctypes.data, self.input.nbytes, 1, self.stream))
        if not self.context.execute_async_v2(self.bindings, self.stream.value):
            raise RuntimeError("Pose inference failed")
        for view, device in self.outputs.values():
            self.check(copy(view.ctypes.data, device, view.nbytes, 2, self.stream))
        self.check(self.cuda.cudaStreamSynchronize(self.stream))
        return self.decoder.run(names, {key: pair[0] for key, pair in self.outputs.items()})


def split_review(base, folder, resources):
    class SplitWristReview(base):
        def __init__(self, model_path):
            info = json.loads((folder / "pose-split.json").read_text())
            if hashlib.sha256(model_path.read_bytes()).hexdigest() != info["source_sha256"]:
                raise ValueError("Split pose model does not match the configured weights")
            self.session = PoseSession(folder, resources)
            self.input_name = "input"
            self.input = self.session.input
            self.input.fill(114)
            self.session.run(None, {self.input_name: self.input})

    return SplitWristReview
