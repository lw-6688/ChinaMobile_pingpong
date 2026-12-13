"""TensorRT 8.5 runtime for the fixed-size Eagle Eye ball engine."""

from contextlib import ExitStack, contextmanager
import ctypes as ct
from math import prod
from time import perf_counter

import numpy as np


def cuda_graph_runner(cuda, check, resources, context, bindings, input_index, output_index,
                      input_shape, output_shape, record):
    handle = ct.c_void_p
    out_handle = ct.POINTER(handle)
    signatures = {
        "cudaMallocHost": [out_handle, ct.c_size_t], "cudaFreeHost": [handle],
        "cudaStreamCreateWithFlags": [out_handle, ct.c_uint], "cudaStreamDestroy": [handle],
        "cudaStreamBeginCapture": [handle, ct.c_int], "cudaStreamEndCapture": [handle, out_handle],
        "cudaStreamSynchronize": [handle], "cudaGraphDestroy": [handle],
        "cudaGraphInstantiate": [out_handle, handle, out_handle, ct.c_char_p, ct.c_size_t],
        "cudaGraphExecDestroy": [handle], "cudaGraphLaunch": [handle, handle],
        "cudaMemcpyAsync": [handle, handle, ct.c_size_t, ct.c_int, handle],
    }
    for name, args in signatures.items():
        getattr(cuda, name).argtypes = args

    def pinned_array(shape):
        values = ct.c_float * prod(shape)
        pointer = handle()
        check(cuda.cudaMallocHost(ct.byref(pointer), ct.sizeof(values)))
        resources.callback(cuda.cudaFreeHost, pointer)
        return np.ctypeslib.as_array(values.from_address(pointer.value)).reshape(shape)

    inputs = pinned_array(input_shape)
    outputs = pinned_array(output_shape)
    stream = handle()
    check(cuda.cudaStreamCreateWithFlags(ct.byref(stream), 1))
    resources.callback(cuda.cudaStreamDestroy, stream)

    def enqueue():
        check(cuda.cudaMemcpyAsync(bindings[input_index], inputs.ctypes.data, inputs.nbytes, 1, stream))
        if not context.execute_async_v2(bindings, stream.value):
            raise RuntimeError("TensorRT async inference failed")
        check(cuda.cudaMemcpyAsync(outputs.ctypes.data, bindings[output_index], outputs.nbytes, 2, stream))

    # TensorRT initializes shape resources on the first enqueue.
    inputs.fill(0)
    enqueue()
    check(cuda.cudaStreamSynchronize(stream))
    graph = handle()
    check(cuda.cudaStreamBeginCapture(stream, 1))
    try:
        enqueue()
    finally:
        status = cuda.cudaStreamEndCapture(stream, ct.byref(graph))
        if graph.value:
            resources.callback(cuda.cudaGraphDestroy, graph)
    check(status)
    executable = handle()
    check(cuda.cudaGraphInstantiate(ct.byref(executable), graph, None, None, 0))
    resources.callback(cuda.cudaGraphExecDestroy, executable)

    def infer(array):
        started = perf_counter()
        if array is not inputs:
            np.copyto(inputs, array)
        submitted = perf_counter()
        check(cuda.cudaGraphLaunch(executable, stream))
        check(cuda.cudaStreamSynchronize(stream))
        if record is not None:
            record("host_staging", submitted - started)
            record("graph_transfers_and_execute", perf_counter() - submitted)
        return outputs

    return infer, inputs


@contextmanager
def trt_ball(path, *, batch_size=1, record=None, graph=False, image_size=(384, 216)):
    import tensorrt as trt

    cuda = ct.CDLL("libcudart.so.11.0")
    cuda.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
    cuda.cudaFree.argtypes = [ct.c_void_p]
    cuda.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
    cuda.cudaGetErrorString.argtypes = [ct.c_int]
    cuda.cudaGetErrorString.restype = ct.c_char_p

    def check(status):
        if status:
            raise RuntimeError(cuda.cudaGetErrorString(status).decode())

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Unable to deserialize TensorRT engine {path}")
    context = engine.create_execution_context()
    input_index = engine.get_binding_index("input")
    output_index = engine.get_binding_index("output")
    width, height = image_size
    input_shape = (batch_size, 9, height, width)
    output_shape = (batch_size, 3, height, width)
    if not context.set_binding_shape(input_index, input_shape):
        raise RuntimeError(f"TensorRT engine rejects ball input shape {input_shape}")
    if tuple(context.get_binding_shape(output_index)) != output_shape:
        raise RuntimeError("Unexpected ball heatmap shape")
    if any(engine.get_binding_dtype(index) != trt.float32 for index in (input_index, output_index)):
        raise RuntimeError("Expected float32 input and output bindings")

    bindings = [0] * engine.num_bindings
    with ExitStack() as resources:
        for index, shape in ((input_index, input_shape), (output_index, output_shape)):
            pointer = ct.c_void_p()
            check(cuda.cudaMalloc(ct.byref(pointer), prod(shape) * np.dtype(np.float32).itemsize))
            resources.callback(cuda.cudaFree, pointer)
            bindings[index] = pointer.value

        if graph:
            infer, inputs = cuda_graph_runner(cuda, check, resources, context, bindings, input_index,
                                              output_index, input_shape, output_shape, record)
            yield infer, inputs, f"TensorRT {trt.__version__} with CUDA Graph"
            return

        input_array = np.empty(input_shape, dtype=np.float32)
        output_array = np.empty(output_shape, dtype=np.float32)

        def infer(array):
            started = perf_counter()
            check(cuda.cudaMemcpy(bindings[input_index], array.ctypes.data, array.nbytes, 1))
            uploaded = perf_counter()
            if not context.execute_v2(bindings):
                raise RuntimeError("TensorRT inference failed")
            executed = perf_counter()
            check(cuda.cudaMemcpy(output_array.ctypes.data, bindings[output_index], output_array.nbytes, 2))
            if record is not None:
                downloaded = perf_counter()
                record("upload", uploaded - started)
                record("execute_sync", executed - uploaded)
                record("download", downloaded - executed)
            return output_array

        yield infer, input_array, f"TensorRT {trt.__version__}"
