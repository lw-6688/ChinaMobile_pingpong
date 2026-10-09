"""篮球跟踪器 v2（替换 participant/tracker.py，接口不变）。

相比参考的纯 IoU 跟踪：
  - 每条轨迹带常速度 Kalman 滤波（位置+速度），遮挡/快速运动也能预测位置
  - 两段关联（高/低置信检测）沿用 ByteTrack 思路，但用预测框而非上一帧框做 IoU
  - 可选：关联失败时用中心距离兜底（相机平移时 IoU 失效）

对外接口保持：IoUTracker().update(dets) -> [(track_id, box)]
dets: (n,5) [x1,y1,x2,y2,score]，返回本帧确认的轨迹。
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_TH_HIGH = 0.4
IOU_TH_LOW = 0.25
HIGH_TH = 0.6
LOW_TH = 0.1
MAX_AGE = 30
MIN_HITS = 2
MAX_CENTER_DIST = 0.6      # 归一化中心距离兜底阈值（相对框尺寸）


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a:(n,4) b:(m,4) xyxy -> (n,m)。"""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


class Kalman:
    """常速度模型：状态 [cx,cy,s,r,vx,vy,vs]（s=面积，r=长宽比）。"""

    def __init__(self, x1, y1, x2, y2):
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)
        self.x = np.array([x1 + w / 2, y1 + h / 2, w * h, w / h,
                           0, 0, 0], dtype=np.float64)
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 100.0
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.eye(4, 7)
        self.Q = np.eye(7) * 1e-2
        self.Q[4:, 4:] *= 1e-1
        self.R = np.eye(4) * 1e-1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.box()

    def update(self, x1, y1, x2, y2):
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)
        z = np.array([x1 + w / 2, y1 + h / 2, w * h, w / h])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def box(self):
        cx, cy, s, r = self.x[0], self.x[1], max(self.x[2], 1.0), max(self.x[3], 1e-3)
        w = float(np.sqrt(s * r))
        h = float(s / max(w, 1e-6))
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class _Trk:
    __slots__ = ("tid", "kf", "box", "hits", "age", "time_since_update")

    def __init__(self, tid, box):
        self.tid = tid
        self.kf = Kalman(*box)
        self.box = np.asarray(box, np.float64)
        self.hits, self.age, self.time_since_update = 1, 0, 0


def _center_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """归一化中心距离 + 尺寸比，越小越可能同目标。"""
    ca = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], 1)
    cb = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    sa = np.sqrt((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    sb = np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :]
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    return d / np.maximum((sa + sb) / 2, 1e-6)


class IoUTracker:
    def __init__(self, iou_th_high=IOU_TH_HIGH, iou_th_low=IOU_TH_LOW,
                 high_th=HIGH_TH, low_th=LOW_TH, max_age=MAX_AGE,
                 min_hits=MIN_HITS, max_center=MAX_CENTER_DIST):
        self.iou_th_high, self.iou_th_low = iou_th_high, iou_th_low
        self.high_th, self.low_th = high_th, low_th
        self.max_age, self.min_hits = max_age, min_hits
        self.max_center = max_center
        self.tracks: list[_Trk] = []
        self._next_id = 1

    def _associate(self, dets, det_idx, trk_idx, iou_th, allow_center=False):
        if not det_idx or not trk_idx:
            return {}
        pred = np.stack([self.tracks[t].box for t in trk_idx])
        iou = _iou(dets[det_idx][:, :4], pred)
        cost = np.where(iou >= iou_th, 1.0 - iou, 1e6)
        if allow_center:
            cd = _center_cost(dets[det_idx][:, :4], pred)
            cost = np.where((iou >= iou_th) | (cd <= self.max_center),
                            np.minimum(cost, cd), 1e6)
        r, c = linear_sum_assignment(cost)
        out = {}
        for ri, ci in zip(r, c):
            if cost[ri, ci] < 1e6:
                out[det_idx[ri]] = trk_idx[ci]
        return out

    def update(self, dets: np.ndarray) -> list[tuple[int, np.ndarray]]:
        if dets.size == 0:
            dets = np.zeros((0, 5), np.float32)

        for t in self.tracks:
            t.box = t.kf.predict()
            t.age += 1

        high = [i for i in range(len(dets)) if dets[i, 4] >= self.high_th]
        low = [i for i in range(len(dets)) if self.low_th <= dets[i, 4] < self.high_th]

        matched: dict[int, int] = {}
        matched_trk: set[int] = set()
        all_trk = list(range(len(self.tracks)))
        for d, t in self._associate(dets, high, all_trk, self.iou_th_high).items():
            matched[d] = t; matched_trk.add(t)
        for d, t in self._associate(
                dets, low, [i for i in all_trk if i not in matched_trk],
                self.iou_th_low, allow_center=True).items():
            matched[d] = t; matched_trk.add(t)

        for d, t in matched.items():
            trk = self.tracks[t]
            trk.kf.update(*dets[d, :4])
            trk.box = np.asarray(dets[d, :4], np.float64)
            trk.hits += 1
            trk.time_since_update = 0

        for d in high:
            if d not in matched:
                self.tracks.append(_Trk(self._next_id, dets[d, :4]))
                self._next_id += 1

        out = []
        alive = []
        for trk in self.tracks:
            if trk.time_since_update == 0 and trk.hits >= self.min_hits:
                out.append((trk.tid, trk.box))
            trk.time_since_update += 1
            if trk.time_since_update <= self.max_age:
                alive.append(trk)
        self.tracks = alive
        return out
