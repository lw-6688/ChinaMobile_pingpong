"""Offline trajectory audit. Reads snapshots; never changes the active solution."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "tools"))
from pp_eval import eval_video


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def baseline(traj, win=2, fall=1., rise=1., gap=10, conf=.5, max_dt=999,
             mode="window", smooth=0):
    pts = np.asarray([p for p in traj if p[3] >= conf], dtype=float)
    if len(pts) < 3:
        return []
    if smooth:
        ys = pts[:, 2].copy()
        for j in range(1, len(pts)-1):
            if pts[j+1, 0]-pts[j-1, 0] <= 4:
                ys[j] = np.median(pts[j-1:j+2, 2])
        pts[:, 2] = (1-smooth)*pts[:, 2]+smooth*ys
    out = []
    last = -10000
    for j in range(win, len(pts)-win):
        f, x, y, _ = pts[j]
        if f-last < gap:
            continue
        seg = pts[j-win:j+win+1]
        if np.max(np.diff(seg[:, 0])) > max_dt:
            continue
        if mode == "original":
            accept = y > pts[j-1, 2] and y >= pts[j+1, 2] and y-pts[j-1, 2]>=fall and y-pts[j+1, 2]>=rise
        else:
            accept = y >= seg[:, 2].max() and y-seg[:win, 2].min()>=fall and y-seg[win+1:, 2].min()>=rise
        if accept:
            out.append((int(f), float(x), float(y)))
            last = f
    return out


def velocity_events(traj, win=2, drop=2., gap=8, conf=.75, max_dt=3,
                    reverse=1., suppress_x=False, shift=0, nms="strength"):
    pts = np.asarray([p for p in traj if p[3]>=conf], dtype=float)
    candidates = []
    for j in range(win, len(pts)-win):
        left, right = pts[j-win:j+1], pts[j:j+win+1]
        seg = pts[j-win:j+win+1]
        if np.max(np.diff(seg[:, 0])) > max_dt:
            continue
        def slope(side, axis):
            t=side[:, 0]-side[:, 0].mean()
            return float(t @ side[:, axis] / max(float(t@t),1e-9))
        ly, ry = slope(left,2), slope(right,2)
        strength = ly-ry
        if strength < drop or ly < reverse or ry > -reverse:
            continue
        lx, rx = slope(left,1), slope(right,1)
        if suppress_x and lx*rx < 0 and min(abs(lx),abs(rx))>3:
            continue
        candidates.append((strength,int(pts[j,0])+shift,float(pts[j,1]),float(pts[j,2])))
    chosen=[]
    for strength,f,x,y in sorted(candidates,key=lambda p: -p[0] if nms=="strength" else p[1]):
        if all(abs(f-p[0])>=gap for p in chosen):
            chosen.append((f,x,y))
    return sorted(chosen)


def score(pred_by, videos, gt):
    per=[]
    for v in videos:
        rows=gt[v["video_id"]]
        valid=[(g["frame_id"],g["x"],g["y"]) for g in rows if g.get("valid",True)]
        invalid=[(g["frame_id"],g["x"],g["y"]) for g in rows if not g.get("valid",True)]
        st=eval_video(pred_by.get(v["video_id"],[]),valid,invalid)
        st.update(video_id=v["video_id"],angle=str(v["angle"]).rstrip("度°"))
        per.append(st)
    by={}
    for ang in ["0","45","90"]:
        group=[p for p in per if p["angle"]==ang]
        tp=sum(p["tp"] for p in group);fp=sum(p["fp"] for p in group);fn=sum(p["fn"] for p in group)
        by[ang]={"tp":tp,"fp":fp,"fn":fn,"f1":2*tp/max(2*tp+fp+fn,1)}
    return {"score":sum(p["f1"]*25 for p in by.values()),"angles":by,"videos":per}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--snapshot",default=str(ROOT/"snapshot_20261009"));ap.add_argument("--search",action="store_true")
    a=ap.parse_args();r=Path(a.snapshot)
    videos=json.loads((r/"pp_manifest.json").read_text(encoding="utf-8"))["videos"]
    gt=defaultdict(list)
    for g in read_rows(r/"pp_gt.jsonl"):gt[g["video_id"]].append(g)
    traj=json.loads((r/"traj_cache_ref.json").read_text(encoding="utf-8"))
    actual=defaultdict(list)
    for p in read_rows(r/"pp_predictions_45_80.jsonl"):actual[p["video_id"]].append((p["frame_id"],p["x"],p["y"]))
    report={"actual_45_80":score(actual,videos,gt)}
    for name,params in [("cached_45_80",{}),("original",dict(win=1,fall=2,rise=1,conf=.75,mode="original"))]:
        report[name]=score({vid:baseline(t,**params) for vid,t in traj.items()},videos,gt)
    diagnostics=[];coverage=Counter()
    for v in videos:
        pts=traj[v["video_id"]]
        for g in gt[v["video_id"]]:
            if not g.get("valid",True):continue
            nearby=[p for p in pts if abs(p[0]-g["frame_id"])<=1]
            matched=[p for p in nearby if math.hypot(p[1]-g["x"],p[2]-g["y"])<=50]
            predhit=any(abs(p[0]-g["frame_id"])<=1 and math.hypot(p[1]-g["x"],p[2]-g["y"])<=50 for p in actual[g["video_id"]])
            kind="detected_event" if predhit else "rule_miss" if matched else "position_miss" if nearby else "no_track"
            coverage[kind]+=1
            diagnostics.append({"video_id":v["video_id"],"angle":v["angle"],"frame":g["frame_id"],"gt_xy":[g["x"],g["y"]],"kind":kind,"track_window":[p for p in pts if abs(p[0]-g["frame_id"])<=4]})
    report["gt_coverage"]=dict(coverage);report["events"]=diagnostics
    if a.search:
        results=[]
        for win,fall,rise,gap,conf,max_dt in itertools.product([1,2,3],[.5,1,2,4],[.5,1,2,4],[6,8,10],[.75,.85,.95],[2,4,999]):
            params=dict(win=win,fall=fall,rise=rise,gap=gap,conf=conf,max_dt=max_dt)
            res=score({vid:baseline(t,**params) for vid,t in traj.items()},videos,gt)
            results.append({"family":"window","params":params,**res})
        for win,drop,gap,reverse,max_dt,suppress_x in itertools.product([1,2,3],[2,4,8,12],[6,8,10],[-999,0,1],[2,4],[False,True]):
            params=dict(win=win,drop=drop,gap=gap,reverse=reverse,max_dt=max_dt,suppress_x=suppress_x)
            res=score({vid:velocity_events(t,**params) for vid,t in traj.items()},videos,gt)
            results.append({"family":"velocity","params":params,**res})
        results.sort(key=lambda p:-p["score"])
        report["top_candidates"]=results[:20]
        (ROOT/"search_results.json").write_text(json.dumps(results,ensure_ascii=False),encoding="utf-8")
    (ROOT/"pp_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    compact={k:{sk:sv for sk,sv in v.items() if sk!="videos"} if isinstance(v,dict) else v
             for k,v in report.items() if k not in {"events","top_candidates"}}
    print(json.dumps(compact,ensure_ascii=False,indent=2))
    for p in report.get("top_candidates",[])[:5]:print("CANDIDATE",p["family"],p["params"],round(p["score"],3),p["angles"])


if __name__=="__main__":
    main()
