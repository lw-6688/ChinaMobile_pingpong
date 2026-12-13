#!/usr/bin/env python3
"""乒乓球热图检测器：数据读取 + 增强 + 目标生成（训练/验证共用）。

设计约定（与参赛者代码区解耦，可自由改）：
  - 输入：连续 3 帧（因果，t-2,t-1,t）堆叠 -> (9,H,W) float32，RGB，ImageNet 归一化
  - 目标：当前帧 t 的球心高斯热图 -> (1,H,W)
  - 球心取自标注 label=="ball" 的 bbox 中心（frame_width/height 同标注）
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BALL_LABEL = "ball"


def load_index(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def read_ball_centers(ann_path: str | Path) -> dict[int, tuple[float, float] | None]:
    """frame_id -> (x,y) 或 None。"""
    doc = json.loads(Path(ann_path).read_text(encoding="utf-8"))
    out: dict[int, tuple[float, float] | None] = {}
    for fr in doc["frames"]:
        c = None
        for ann in fr.get("annotations", []):
            if ann.get("label") == BALL_LABEL:
                boxes = ann.get("bbox_xyxy") or []
                if boxes:
                    x1, y1, x2, y2 = boxes[0]
                    c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                break
        out[int(fr["frame_id"])] = c
    return out


def gaussian_target(H: int, W: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    ys = np.arange(H, dtype=np.float32)[:, None]
    xs = np.arange(W, dtype=np.float32)[None, :]
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    return g.astype(np.float32)


def _photometric(img: np.ndarray, rng: random.Random) -> np.ndarray:
    x = img.astype(np.float32)
    # 亮度 / 对比度
    x = (x - 128.0) * rng.uniform(0.8, 1.2) + 128.0 + rng.uniform(-25, 25)
    x = np.clip(x, 0, 255)
    img = x.astype(np.uint8)
    # 运动模糊
    if rng.random() < 0.35:
        k = rng.choice([3, 5, 7])
        if rng.random() < 0.5:
            kernel = np.zeros((k, k), np.float32); kernel[k // 2, :] = 1.0
        else:
            kernel = np.zeros((k, k), np.float32)
            for i in range(k):
                kernel[i, k - 1 - i] = 1.0
        kernel /= kernel.sum()
        img = cv2.filter2D(img, -1, kernel)
    # 高斯噪声
    if rng.random() < 0.2:
        noise = np.random.normal(0, rng.uniform(3, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # JPEG 压缩伪影
    if rng.random() < 0.2:
        q = rng.randint(35, 90)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def make_sample(frames: list[np.ndarray], centers: list[tuple | None],
                H: int, W: int, sigma: float, rng: random.Random,
                aug: bool) -> tuple[np.ndarray, np.ndarray]:
    """frames: 3 张 BGR uint8 (h,w,3)；centers: 对应球心(原图坐标)。返回 (inp(9,H,W), tgt(1,H,W))。"""
    oh, ow = frames[0].shape[:2]
    sx0, sy0 = W / ow, H / oh
    if aug:
        sc = rng.uniform(0.90, 1.14)
        sx, sy = sx0 * sc, sy0 * sc
        tw, th = ow * sx, oh * sy
        tx = rng.uniform(min(0.0, W - tw), max(0.0, W - tw))
        ty = rng.uniform(min(0.0, H - th), max(0.0, H - th))
    else:
        sx, sy, tx, ty = sx0, sy0, 0.0, 0.0
    M = np.array([[sx, 0, tx], [0, sy, ty]], np.float32)

    warped = []
    for f in frames:
        w = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if aug:
            w = _photometric(w, rng)
        warped.append(w)

    tgt = np.zeros((1, H, W), np.float32)
    c = centers[-1]
    if c is not None:
        bx, by = sx * c[0] + tx, sy * c[1] + ty
        if 0 <= bx < W and 0 <= by < H:
            tgt[0] = gaussian_target(H, W, bx, by, sigma)

    norm = []
    for w in warped:
        rgb = w[:, :, ::-1].astype(np.float32) / 255.0
        norm.append((rgb - MEAN) / STD)
    inp = np.concatenate(norm, axis=2).transpose(2, 0, 1)  # (9,H,W)
    return np.ascontiguousarray(inp, np.float32), tgt


def clip_sample_stream(clip: dict, data_root: Path, H: int, W: int, sigma: float,
                       rng: random.Random, aug: bool, stride: int = 1):
    """顺序解码一个 clip，产出 (inp, tgt)。用 deque 维护 3 帧因果栈，避免随机 seek。"""
    ann = read_ball_centers(data_root / clip["ann"])
    cap = cv2.VideoCapture(str(data_root / clip["video"]))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频 {clip['video']}")
    buf = deque(maxlen=3)
    cbuf = deque(maxlen=3)
    fid = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            buf.append(frame)
            cbuf.append(ann.get(fid))
            if len(buf) == 3 and fid % stride == 0:
                yield make_sample(list(buf), list(cbuf), H, W, sigma, rng, aug)
            fid += 1
    finally:
        cap.release()
