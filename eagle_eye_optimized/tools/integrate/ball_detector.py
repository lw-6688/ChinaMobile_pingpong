"""参赛者球检测器（替换 participant/ball_detector.py）。

与官方参考的区别：
  - 输入仍是连续 3 帧因果栈 (1,9,H,W)，但模型输出 **单通道当前帧** 热图（无滞后），
    所以 solution 里上报 frame_id 时 **不要** 再减 1。
  - 尺寸从 288x512 提到 432x768，提升小球分辨率。

放回 participant/ 时把本文件内容覆盖 ball_detector.py，并同步 solution.py 的
shape=(1,9,432,768) 与 warmup 尺寸。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IN_H, IN_W = 432, 768
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCORE_TH = 0.5


class BallDetector:
    """球检测器：外部传入 _infer（输入 (1,9,H,W)，输出概率热图 (1,1,H,W)）。"""

    def __init__(self, infer_fn, onnx_path: str | Path, score_th: float = SCORE_TH):
        self._infer = infer_fn
        self.onnx_path = Path(onnx_path)
        self.score_th = float(score_th)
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
        """返回 {"x","y","conf"}（原分辨率像素）或 None。当前帧结果（无滞后）。"""
        self._buf.append(self._normalize(frame_rgb))
        self._buf = self._buf[-3:]
        inp = np.concatenate(self._buf, axis=0)[None]  # (1,9,H,W)
        heat = self._infer(inp)[0, 0]                  # (H,W) 概率
        mask = heat > self.score_th
        if not mask.any():
            return None
        ys, xs = np.nonzero(mask)
        w = heat[ys, xs].astype(np.float64)
        total = w.sum()
        cx = float((xs * w).sum() / total)
        cy = float((ys * w).sum() / total)
        return {"x": cx * orig_w / IN_W, "y": cy * orig_h / IN_H,
                "conf": float(heat[mask].max())}
