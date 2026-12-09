"""Single-GPU adapter for the V4 baseline. Only model execution is swapped."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
from onnx2torch import convert
import torch

from core import trt
from . import solution as v4


INPUT_SHAPE = (1, 9, 288, 512)
OUTPUT_SHAPE = (1, 3, 288, 512)


class TorchBufferedInfer:
    def __init__(self, model):
        self.stream = torch.cuda.Stream()
        self.host_input = torch.empty(INPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.host_output = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, pin_memory=True)
        self.input_array = self.host_input.numpy()
        self.output_array = self.host_output.numpy()
        self.device_input = torch.empty(INPUT_SHAPE, dtype=torch.float16, device='cuda', memory_format=torch.channels_last)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.stream(self.stream):
                self.device_input.zero_()
                for _ in range(3):
                    output = model(self.device_input)
            self.stream.synchronize()
            with torch.cuda.graph(self.graph, stream=self.stream):
                output_fp16 = model(self.device_input)
                self.output = output_fp16.float().contiguous()

    def __call__(self, array):
        if not np.shares_memory(array, self.input_array):
            np.copyto(self.input_array, array)
        with torch.no_grad(), torch.cuda.stream(self.stream):
            self.device_input.copy_(self.host_input, non_blocking=True)
            self.graph.replay()
            self.host_output.copy_(self.output, non_blocking=True)
        self.stream.synchronize()
        return self.output_array


class Solution(v4.Solution):
    def prepare(self, context):
        loaded = None
        self.trace_path = Path(context.output_dir) / 'detector_tracks.jsonl'

        def load_model(onnx, *_args, **_kwargs):
            nonlocal loaded
            if loaded is None:
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
                with torch.no_grad(), warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    model = convert(str(onnx)).eval().cuda().to(memory_format=torch.channels_last).half()
                    sample = torch.zeros(INPUT_SHAPE, dtype=torch.float16, device='cuda').contiguous(memory_format=torch.channels_last)
                    loaded = torch.jit.freeze(torch.jit.trace(model, sample, check_trace=False, strict=False).eval())
            return loaded, 'compatibility'

        saved_loader, saved_buffer = trt.load_or_build, v4.BufferedTrtInfer
        try:
            trt.load_or_build, v4.BufferedTrtInfer = load_model, TorchBufferedInfer
            super().prepare(context)
        finally:
            trt.load_or_build, v4.BufferedTrtInfer = saved_loader, saved_buffer
        context.info['backend'] = 'pytorch_cuda_fp16_onnx2torch'
        context.info['runtime'] = 'single_gpu_original_and_reflected_cuda_graph_buffers'
        context.info['torch_version'] = torch.__version__

    def process_frame(self, frame_rgb, frame_meta):
        result = super().process_frame(frame_rgb, frame_meta)
        count = frame_meta['frame_id'] + 1
        if count % 900 == 0:
            print(f'{frame_meta["video_id"]}: {count} frames processed', flush=True)
        return result

    def finish_video(self, video_meta):
        result = super().finish_video(video_meta)
        with self.trace_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps({'video_id': video_meta.video_id, 'trajectory': self.trajectory}) + '\n')
        return result
