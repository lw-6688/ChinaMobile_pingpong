"""官方参考球检测器（288x512，3 帧栈，ch1 输出，固有 1 帧滞后）。仅用于调参对比。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IN_H, IN_W = 288, 512
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH = 0.7
OUT_CHANNEL = 1


class RefBallDetector:
    def __init__(self, infer_fn, onnx_path: str | Path):
        self._infer = infer_fn
        self.onnx_path = Path(onnx_path)
        self._blank = self._normalize(np.zeros((IN_H, IN_W, 3), np.uint8))
        self.reset()

    @staticmethod
    def _normalize(frame_rgb: np.ndarray) -> np.ndarray:
        x = cv2.resize(frame_rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - _MEAN) / _STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def reset(self) -> None:
        self._buf = [self._blank, self._blank]

    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        self._buf.append(self._normalize(frame_rgb))
        self._buf = self._buf[-3:]
        inp = np.concatenate(self._buf, axis=0)[None]
        heat = self._infer(inp)[0, OUT_CHANNEL]
        mask = heat > SCORE_TH
        if not mask.any():
            return None
        ys, xs = np.nonzero(mask)
        w = heat[ys, xs].astype(np.float64)
        total = w.sum()
        cx = float((xs * w).sum() / total)
        cy = float((ys * w).sum() / total)
        return {"x": cx * orig_w / IN_W, "y": cy * orig_h / IN_H,
                "conf": float(heat[mask].max())}
