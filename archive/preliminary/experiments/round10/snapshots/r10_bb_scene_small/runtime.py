"""Participant-owned buffer reuse; the contest framework remains unchanged."""
from __future__ import annotations

import numpy as np


class BufferedTrtInfer:
    """Use one stream for copies and execution, with persistent host/device storage."""
    def __init__(self, model):
        import torch
        self.model = model
        self.torch = torch
        self.stream = torch.cuda.Stream()
        self.host_input = torch.empty(model.input_shape, dtype=torch.float32, pin_memory=True)
        self.host_output = torch.empty(model.output_shape, dtype=torch.float32, pin_memory=True)
        self.input_array = self.host_input.numpy()
        self.output_array = self.host_output.numpy()
        self.device_input = torch.empty(model.input_shape, dtype=torch.float32, device='cuda')
        self.device_output = torch.empty(model.output_shape, dtype=torch.float32, device='cuda')
        self.bindings = [0] * model.engine.num_bindings
        self.bindings[model._input_idx] = self.device_input.data_ptr()
        self.bindings[model._output_idx] = self.device_output.data_ptr()

    def __call__(self, array):
        if tuple(array.shape) != self.model.input_shape or array.dtype != np.float32:
            raise ValueError('Unexpected detector input shape or dtype')
        if not np.shares_memory(array, self.input_array):
            np.copyto(self.input_array, array)
        with self.torch.cuda.stream(self.stream):
            self.device_input.copy_(self.host_input, non_blocking=True)
            ok = self.model.context.execute_async_v2(self.bindings, self.stream.cuda_stream)
            if not ok:
                raise RuntimeError('TensorRT execution failed')
            self.host_output.copy_(self.device_output, non_blocking=True)
        self.stream.synchronize()
        return self.output_array


def buffered_detector(base_class):
    class BufferedPlayerDetector(base_class):
        def __init__(self, *args, input_buffer=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._input_buffer = (input_buffer if input_buffer is not None else
                                  np.empty((1, 3, self.in_h, self.in_w), np.float32))
            self._canvas = np.empty((self.in_h, self.in_w, 3), np.uint8)
            self._placement = None

        def _letterbox(self, frame_rgb):
            import cv2
            h, w = frame_rgb.shape[:2]
            s = min(self.in_w / w, self.in_h / h)
            nw, nh = int(round(w * s)), int(round(h * s))
            resized = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            ox, oy = (self.in_w - nw) // 2, (self.in_h - nh) // 2
            placement = (ox, oy, nw, nh)
            if placement != self._placement:
                self._canvas.fill(114)
                self._placement = placement
            self._canvas[oy:oy + nh, ox:ox + nw] = resized
            np.divide(self._canvas.transpose(2, 0, 1), np.float32(255.0),
                      out=self._input_buffer[0], casting='unsafe')
            return self._input_buffer, (s, ox, oy)
    return BufferedPlayerDetector
