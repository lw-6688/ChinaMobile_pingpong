#!/usr/bin/env python3
"""篮球球员跟踪 · 本地评分器（IDF1 / MOTA / IDSW，复刻官方口径的近似）

用法：
    python3 bb_eval.py \
        --pred  <output>/basketball/predictions.jsonl \
        --manifest <in_dir>/basketball/manifest.json \
        --gt   <in_dir>/basketball/gt_public.jsonl

口径（赛题详情 + 工程 validate.py 注释）：
  - 帧内：预测框与 GT 框 IoU >= 0.5，经 Hungarian 一对一分配 -> TP
  - 回放等 GT 无框时段：全部预测计 FP
  - GT 有框帧的未匹配预测：默认不计 FP（--fp-strict 可切换为标准 MOTA 口径）
  - 每帧预测数上限 15，按输出顺序保留前 15，超出部分一律计 FP
  - IDSW：同一 GT 的匹配对象（pred track_id）发生更换计一次
  - IDF1：轨迹级全局一对一分配后的 2*IDTP/(2*IDTP+IDFP+IDFN)
  - 算法效果分 = (0.6*IDF1 + 0.4*MOTA) * 75

说明：官方脚本未公开，本器为等价近似。IDF1/IDSW 用标准 MOT 定义。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_TH = 0.5
BIG = 1e9
FRAME_CAP = 15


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


def _iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (n,4) b (m,4) xyxy -> (n,m)。"""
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


def _match_frame(pred_boxes, gt_boxes) -> list[tuple[int, int]]:
    iou = _iou_mat(np.asarray(pred_boxes, float), np.asarray(gt_boxes, float))
    cost = np.where(iou >= IOU_TH, 1.0 - iou, BIG)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] < BIG]


def eval_dataset(pred_rows, gt_rows, vids, fp_strict=False, cap=FRAME_CAP) -> dict:
    # 按 (vid, frame) 分组，保留输出顺序
    pred_by_f: dict[tuple, list[tuple[int, tuple]]] = defaultdict(list)
    for p in pred_rows:
        pred_by_f[(p["video_id"], int(p["frame_id"]))].append(
            (int(p["track_id"]), tuple(float(v) for v in p["bbox"])))
    gt_by_f: dict[tuple, list[tuple[int, tuple]]] = defaultdict(list)
    for g in gt_rows:
        gt_by_f[(g["video_id"], int(g["frame_id"]))].append(
            (int(g["track_id"]), tuple(float(v) for v in g["bbox"])))

    total_gt = 0
    total_pred = 0
    frame_tp = 0
    fn = 0
    fp = 0
    cap_fp = 0
    # 轨迹级匹配计数: (gt_key -> pred_key -> 命中帧数)
    counts: dict[tuple, dict[tuple, int]] = defaultdict(lambda: defaultdict(int))
    # 每个 gt 的匹配 pred 序列（按帧）用于 IDSW
    gt_match_seq: dict[tuple, list[tuple[int, tuple]]] = defaultdict(list)
    # 每个 gt 出现在哪些帧（用于 FN/IDFN 由 total_gt 汇总即可）
    per_video = defaultdict(lambda: {"gt": 0, "pred": 0, "tp": 0, "fn": 0, "fp": 0})

    all_keys = set(pred_by_f) | set(gt_by_f)
    for (vid, frame) in sorted(all_keys):
        plist = pred_by_f.get((vid, frame), [])
        kept = plist[:cap]
        excess = len(plist) - len(kept)
        glist = gt_by_f.get((vid, frame), [])
        pv = per_video[vid]

        total_gt += len(glist)
        total_pred += len(kept)
        pv["gt"] += len(glist)
        pv["pred"] += len(kept)

        if excess:
            cap_fp += excess
            fp += excess
            pv["fp"] += excess

        if not glist:                      # 回放等无 GT 帧：全部预测计 FP
            fp += len(kept)
            pv["fp"] += len(kept)
            continue

        if not kept:
            fn += len(glist)
            pv["fn"] += len(glist)
            continue

        pairs = _match_frame([b for _, b in kept], [b for _, b in glist])
        frame_tp += len(pairs)
        pv["tp"] += len(pairs)
        pv["fn"] += len(glist) - len(pairs)
        fn += len(glist) - len(pairs)

        matched_pred = {i for i, _ in pairs}
        unmatched = [i for i in range(len(kept)) if i not in matched_pred]
        if fp_strict:
            fp += len(unmatched)
            pv["fp"] += len(unmatched)

        for pi, gi in pairs:
            gkey = (vid, glist[gi][0])
            pkey = (vid, kept[pi][0])
            counts[gkey][pkey] += 1
            gt_match_seq[gkey].append((frame, pkey))

    # —— IDF1：轨迹级全局一对一分配，最大化一致命中 ——
    gt_keys = list(counts.keys())
    pred_keys = sorted({pk for d in counts.values() for pk in d})
    idtp = 0
    if gt_keys and pred_keys:
        pidx = {k: i for i, k in enumerate(pred_keys)}
        C = np.zeros((len(gt_keys), len(pred_keys)))
        for i, gk in enumerate(gt_keys):
            for pk, n in counts[gk].items():
                C[i, pidx[pk]] = n
        r, c = linear_sum_assignment(-C)
        idtp = int(C[r, c].sum())
    idfp = total_pred - idtp
    idfn = total_gt - idtp
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0

    # —— IDSW：同一 GT 的匹配对象发生更换 ——
    idsw = 0
    for gk, seq in gt_match_seq.items():
        seq.sort(key=lambda t: t[0])
        prev = None
        for _f, pk in seq:
            if prev is not None and pk != prev:
                idsw += 1
            prev = pk

    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else 0.0
    score = (0.6 * idf1 + 0.4 * mota) * 75
    return {
        "total_gt": total_gt, "total_pred": total_pred,
        "tp": frame_tp, "fn": fn, "fp": fp, "cap_fp": cap_fp, "idsw": idsw,
        "idtp": idtp, "idfp": idfp, "idfn": idfn,
        "idf1": round(idf1, 4), "mota": round(mota, 4),
        "effect_score_75": round(score, 3),
        "per_video": {k: dict(v) for k, v in per_video.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="篮球球员跟踪评分")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--fp-strict", action="store_true",
                    help="将 GT 有框帧的未匹配预测也计 FP（标准 MOTA 口径）")
    ap.add_argument("--cap", type=int, default=FRAME_CAP)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    vids = load_manifest(a.manifest)
    gt_rows = load_jsonl(a.gt)
    pred_rows = [p for p in load_jsonl(a.pred) if p["video_id"] in vids]
    res = eval_dataset(pred_rows, gt_rows, vids, a.fp_strict, a.cap)

    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0

    print("=" * 56)
    print("篮球球员跟踪评分（本地近似）")
    print("=" * 56)
    print(f"  GT 框={res['total_gt']}  预测框={res['total_pred']}  "
          f"TP={res['tp']}  FN={res['fn']}  FP={res['fp']}"
          + (f"（含超上限 {res['cap_fp']}）" if res["cap_fp"] else ""))
    print(f"  IDTP={res['idtp']} IDFP={res['idfp']} IDFN={res['idfn']} "
          f"IDSW={res['idsw']}")
    print(f"  IDF1={res['idf1']:.4f}   MOTA={res['mota']:.4f}")
    print(f"  算法效果分 = (0.6*{res['idf1']:.3f} + 0.4*{res['mota']:.3f})*75 "
          f"= {res['effect_score_75']:.2f} / 75")
    for vid, s in res["per_video"].items():
        print(f"    {vid}: gt={s['gt']} pred={s['pred']} tp={s['tp']} "
              f"fn={s['fn']} fp={s['fp']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
