#!/usr/bin/env python3
"""落点判定参数网格搜索（public 集）。

流程：用当前 ball.onnx 跑一遍 public，收集每视频球轨迹（缓存到 traj_cache.npz），
然后对参数网格逐个评估分视角 F1，输出最优参数。

用法（实例上，需 LD_LIBRARY_PATH 指向 torch/lib）:
    cd /participant
    LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib \
      /opt/conda/envs/conda_env/bin/python3 tools/tune_landing.py \
        --input pingpang/public_data --decoder cpu
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/participant")
sys.path.insert(0, str(ROOT / "pingpang"))
sys.path.insert(0, str(ROOT / "tools"))

from core.dataset import load_manifest            # noqa: E402
from core.decoder import decode_video             # noqa: E402
from pp_eval import eval_video                    # noqa: E402


def collect_trajs(args) -> dict[str, list]:
    from core.trt import load_or_build

    if args.ref:
        from ref_detector import IN_H, IN_W, RefBallDetector as Det
        onnx = Path(args.onnx or "/participant/pingpang/participant/weights/ball_ref.onnx.bak")
        lag = 1
    else:
        from participant.ball_detector import IN_H, IN_W, BallDetector as Det
        onnx = Path(args.onnx or "/participant/pingpang/participant/weights/ball.onnx")
        lag = 0
    model, how = load_or_build(onnx, ROOT / "tools/_trt_cache_tune",
                               input_name="input", shape=(1, 9, IN_H, IN_W),
                               log=print)
    print(f"detector backend: {how}  onnx={onnx.name}  ref={args.ref}")
    det = Det(model.infer, onnx) if args.ref else Det(model.infer, onnx, score_th=args.detect_th)
    det.detect(np.zeros((IN_H, IN_W, 3), np.uint8), IN_W, IN_H)

    videos = load_manifest(args.input + "/manifest.json")
    trajs = {}
    for meta in videos:
        det.reset()
        traj = []
        for fid, img in decode_video(meta, args.input, args.decoder):
            d = det.detect(img, meta.width, meta.height)
            if d is not None:
                traj.append((max(0, fid - lag), d["x"], d["y"], d["conf"]))
        trajs[meta.video_id] = traj
        print(f"  {meta.video_id} [{meta.angle}] traj={len(traj)}")
    return trajs


def load_gt(path):
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for g in rows:
        by[g["video_id"]].append(g)
    return by


def norm_angle(a):
    return str(a).strip().rstrip("度").strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "pingpang/public_data"))
    ap.add_argument("--decoder", choices=["gpu", "cpu"], default="cpu")
    ap.add_argument("--cache", default=str(ROOT / "tools/traj_cache.json"))
    ap.add_argument("--detect-th", type=float, default=0.1,
                    help="检测器内部阈值（压低，把候选交给 conf_th 网格过滤）")
    ap.add_argument("--ref", action="store_true", help="用官方参考检测器（288x512, 滞后1帧）")
    ap.add_argument("--onnx", default=None, help="指定检测模型路径")
    ap.add_argument("--tag", default="", help="缓存文件名后缀")
    ap.add_argument("--topk", type=int, default=10)
    a = ap.parse_args()

    cache = Path(a.cache)
    if cache.exists():
        trajs = {k: [tuple(x) for x in v] for k, v in
                 json.loads(cache.read_text()).items()}
        print(f"载入轨迹缓存 {cache}")
    else:
        trajs = collect_trajs(a)
        cache.write_text(json.dumps({k: v for k, v in trajs.items()}))

    from participant.solution import detect_landings
    videos = load_manifest(a.input + "/manifest.json")
    gt = load_gt(a.input + "/gt_public.jsonl")
    vmeta = {v.video_id: v for v in videos}

    grid = {
        "win": [1, 2, 3, 4],
        "fall": [1.0, 2.0, 3.0, 4.0, 6.0],
        "rise": [0.5, 1.0, 2.0, 3.0],
        "min_gap": [8, 10, 12],
        "conf_th": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    }
    keys = list(grid)
    results = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = dict(zip(keys, combo))
        rows = []
        for vid, meta in vmeta.items():
            gts = gt.get(vid, [])
            valid = [(int(g["frame_id"]), float(g["x"]), float(g["y"]))
                     for g in gts if g.get("valid", True)]
            invalid = [(int(g["frame_id"]), float(g["x"]), float(g["y"]))
                       for g in gts if not g.get("valid", True)]
            lands = detect_landings(trajs.get(vid, []), p)
            preds = [(int(l.frame_id), float(l.x), float(l.y)) for l in lands]
            st = eval_video(preds, valid, invalid)
            st["angle"] = norm_angle(meta.angle)
            rows.append(st)
        f1s = {}
        for ang in ("0", "45", "90"):
            sub = [r for r in rows if r["angle"] == ang]
            tp = sum(r["tp"] for r in sub); fp = sum(r["fp"] for r in sub); fn = sum(r["fn"] for r in sub)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1s[ang] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        score = sum(f1s[a2] * 25 for a2 in ("0", "45", "90"))
        results.append({"params": p, "f1": {k: round(v, 4) for k, v in f1s.items()},
                        "score": round(score, 3)})

    results.sort(key=lambda r: -r["score"])
    print("\n===== TOP results =====")
    for r in results[:a.topk]:
        print(f"  score={r['score']:.2f}  f1={r['f1']}  {r['params']}")
    best = results[0]
    print("\nBEST:", json.dumps(best, ensure_ascii=False))
    (ROOT / "tools/best_params.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
