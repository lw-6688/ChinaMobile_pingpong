#!/usr/bin/env python3
"""乒乓球落点检测 · 本地评分器（复刻官方初赛口径）

用法：
    python3 pp_eval.py \
        --pred  <output>/pingpang/predictions.jsonl \
        --manifest <in_dir>/pingpang/manifest.json \
        --gt   <in_dir>/pingpang/gt_public.jsonl

匹配口径（赛题详情）：
  - 帧号容错 ±1、位置容错 50px，一对一匹配（每 GT、每 pred 至多命中一次）
  - GT 中 valid=false 的干扰点（二次弹跳/桌边反弹/遮挡）：命中与否都不影响得分
      -> 预测命中该类点：既不计 TP，也不计 FP
      -> 该类点漏检：不计 FN
  - 按 0°/45°/90° 分视角统计 micro-P/R/F1
  - 算法效果分 = F1_0°*25 + F1_45°*25 + F1_90°*25

说明：官方脚本未公开，本器为等价近似（最大化 TP 的一对一 Hungarian 匹配）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

FRAME_TOL = 1
DIST_TOL = 50.0
BIG = 1e9
ANGLES = ["0", "45", "90"]


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest(path: str | Path) -> dict[str, dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return {v["video_id"]: v for v in doc["videos"]}


def norm_angle(a: str) -> str:
    s = str(a).strip().rstrip("度").strip()
    return s


def _feasible(pred: tuple, gt: tuple) -> bool:
    return abs(pred[0] - gt[0]) <= FRAME_TOL and math.hypot(
        pred[1] - gt[1], pred[2] - gt[2]) <= DIST_TOL


def _match(preds: list[tuple], gts: list[tuple]) -> list[tuple[int, int]]:
    """preds/gts: list of (frame,x,y)。返回可行的一对一 (pred_idx, gt_idx)（最大化命中数）。"""
    if not preds or not gts:
        return []
    cost = np.full((len(preds), len(gts)), BIG, dtype=np.float64)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if _feasible(p, g):
                cost[i, j] = math.hypot(p[1] - g[1], p[2] - g[2])
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] < BIG]


def eval_video(preds: list[tuple], valid_gt: list[tuple],
               invalid_gt: list[tuple]) -> dict:
    """单视频统计。preds/gt 元素为 (frame,x,y)。"""
    valid_pairs = _match(preds, valid_gt)
    tp = len(valid_pairs)
    used_pred = {i for i, _ in valid_pairs}

    # 剩余预测与 valid=false 干扰点匹配 -> 忽略（既非 TP 也非 FP）
    leftover = [i for i in range(len(preds)) if i not in used_pred]
    invalid_pairs = _match([preds[i] for i in leftover], invalid_gt)
    ignored = {leftover[i] for i, _ in invalid_pairs}

    fp = len(leftover) - len(ignored)
    fn = len(valid_gt) - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "n_pred": len(preds), "n_gt": len(valid_gt),
            "n_ignored": len(ignored), "n_invalid_gt": len(invalid_gt)}


def agg(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="乒乓球落点评分")
    ap.add_argument("--pred", required=True, help="predictions.jsonl")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gt", required=True, help="gt_public.jsonl")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    a = ap.parse_args(argv)

    vids = load_manifest(a.manifest)
    gt_rows = load_jsonl(a.gt)
    pred_rows = load_jsonl(a.pred)

    gt_by_vid: dict[str, list[dict]] = defaultdict(list)
    for g in gt_rows:
        gt_by_vid[g["video_id"]].append(g)
    pred_by_vid: dict[str, list[tuple]] = defaultdict(list)
    for p in pred_rows:
        pred_by_vid[p["video_id"]].append(
            (int(p["frame_id"]), float(p["x"]), float(p["y"])))

    per_video = []
    angle_rows: dict[str, list[dict]] = defaultdict(list)
    for vid, meta in vids.items():
        vgt = gt_by_vid.get(vid, [])
        valid = [(int(g["frame_id"]), float(g["x"]), float(g["y"]))
                 for g in vgt if g.get("valid", True)]
        invalid = [(int(g["frame_id"]), float(g["x"]), float(g["y"]))
                   for g in vgt if not g.get("valid", True)]
        pr = pred_by_vid.get(vid, [])
        st = eval_video(pr, valid, invalid)
        ang = norm_angle(meta.get("angle", "?"))
        st["video_id"], st["angle"] = vid, ang
        per_video.append(st)
        angle_rows[ang].append(st)

    per_angle = {ang: agg(angle_rows[ang]) for ang in ANGLES if angle_rows[ang]}
    # 其他未列角度（容错展示）
    for ang, rows in angle_rows.items():
        if ang not in per_angle:
            per_angle[ang] = agg(rows)
    overall = agg(per_video)

    f1 = {ang: per_angle.get(ang, {}).get("f1", 0.0) for ang in ANGLES}
    score = round(sum(f1[a] * 25 for a in ANGLES), 3)

    result = {"per_angle": per_angle, "overall": overall,
              "f1_by_angle": f1, "effect_score_75": score,
              "per_video": per_video}

    if a.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0

    print("=" * 56)
    print("乒乓球落点评分（本地近似）")
    print("=" * 56)
    for ang in ANGLES:
        if ang in per_angle:
            m = per_angle[ang]
            print(f"  {ang:>3}°  P={m['precision']:.3f}  R={m['recall']:.3f}  "
                  f"F1={m['f1']:.3f}  (TP={m['tp']} FP={m['fp']} FN={m['fn']})")
        else:
            print(f"  {ang:>3}°  (无视频)")
    print("-" * 56)
    print(f"  overall P={overall['precision']:.3f} R={overall['recall']:.3f} "
          f"F1={overall['f1']:.3f}")
    print(f"  算法效果分 = {f1['0']*25:.2f} + {f1['45']*25:.2f} + "
          f"{f1['90']*25:.2f} = {score:.2f} / 75")
    worst = sorted(per_video, key=lambda r: (r["tp"] - r["n_gt"]))[:5]
    if worst:
        print("  最差视频:")
        for r in worst:
            print(f"    {r['video_id']} [{r['angle']}°] "
                  f"TP={r['tp']}/{r['n_gt']} FP={r['fp']} 命中率="
                  f"{(r['tp']/r['n_gt'] if r['n_gt'] else 0):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
