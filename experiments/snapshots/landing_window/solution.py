"""参赛者落点方案（最终版）：官方参考球检测器 + 改进的窗口落点判据。

检测器：官方参考 ball.onnx（288x512，3 帧栈，ch1 输出，固有 1 帧滞后）。
  处理第 fid 帧时返回的是第 fid-1 帧的球位，故轨迹帧号记为 fid-1。

落点判据：窗口内局部极大 + 左右幅值门控（比参考的相邻两点比较更抗噪）。
  参数由 tools/tune_landing.py 在 public 集上网格搜索得到（best_params.json）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.types import Landing, RunContext, VideoMeta

from .base_solution import BaseSolution
from .ball_detector import IN_H, IN_W, BallDetector

# public 集调优结果（score 45.80 / 75）
PARAMS = {
    "win": 2,
    "fall": 1.0,
    "rise": 1.0,
    "min_gap": 10,
    "conf_th": 0.5,
}
CONF_TH = 0.5
LAG = 1   # 参考检测器固有 1 帧滞后


def detect_landings(traj: list[tuple[int, float, float, float]],
                    params: dict) -> list[Landing]:
    """traj: [(frame_id, x, y, conf)]（frame_id 已纠正滞后）。"""
    win = int(params["win"])
    fall_t, rise_t = float(params["fall"]), float(params["rise"])
    min_gap = int(params["min_gap"])
    conf_th = float(params["conf_th"])

    pts = [(f, x, y) for (f, x, y, c) in traj if c >= conf_th]
    out: list[Landing] = []
    last_emit = -10_000
    n = len(pts)
    for j in range(win, n - win):
        f, x, y = pts[j]
        if f - last_emit < min_gap:
            continue
        lo = max(0, j - win)
        hi = min(n, j + win + 1)
        seg = [pts[k][2] for k in range(lo, hi)]
        if y < max(seg):
            continue
        left_min = min(pts[k][2] for k in range(lo, j))
        right_min = min(pts[k][2] for k in range(j + 1, hi))
        if (y - left_min) >= fall_t and (y - right_min) >= rise_t:
            out.append(Landing(frame_id=int(f), x=float(x), y=float(y)))
            last_emit = f
    return out


class Solution(BaseSolution):
    def prepare(self, context: RunContext) -> None:
        onnx_path = Path(__file__).resolve().parent / "weights" / "ball.onnx"
        assert onnx_path.exists(), f"缺少权重: {onnx_path}"
        from core.trt import load_or_build
        trt_cache = Path(context.output_dir) / "trt_cache"
        model, how = load_or_build(
            onnx_path, trt_cache, input_name="input",
            shape=(1, 9, IN_H, IN_W), log=print)
        self.det = BallDetector(model.infer, onnx_path)
        self.det.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)
        context.info["backend"] = f"tensorrt_{how}"
        self.traj: list[tuple[int, float, float, float]] = []

    def reset(self, video_meta: VideoMeta) -> None:
        self.det.reset()
        self.traj = []

    def process_frame(self, frame_rgb, frame_meta) -> list[Landing]:
        fid = frame_meta["frame_id"]
        det = self.det.detect(frame_rgb, frame_meta["width"], frame_meta["height"])
        if det is not None and det["conf"] >= CONF_TH:
            self.traj.append((max(0, fid - LAG), det["x"], det["y"], det["conf"]))
        return []

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        return detect_landings(self.traj, PARAMS)
