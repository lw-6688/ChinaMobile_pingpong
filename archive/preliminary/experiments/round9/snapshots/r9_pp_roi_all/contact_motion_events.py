"""Require continuous flight on both sides of a projected contact candidate."""
from __future__ import annotations
import numpy as np
from .landing_events import PARAMS


def detect_events(trajectory, params=None):
    p = {**PARAMS, **(params or {})}
    by_frame = {}
    for row in trajectory:
        f, x, y, conf = row
        if conf < p['min_confidence'] or not np.isfinite(row).all():
            continue
        if f not in by_frame or conf > by_frame[f][3]:
            by_frame[f] = row
    pts = np.asarray([by_frame[f] for f in sorted(by_frame)], dtype=np.float64)
    window = int(p['window'])
    if len(pts) < 2*window+1:
        return []

    def velocity(side, axis):
        t = side[:,0]-side[:,0].mean()
        return float(t @ side[:,axis]/max(float(t @ t),1e-9))

    def continuous(side):
        v = np.diff(side[:,1:3],axis=0)/np.diff(side[:,0])[:,None]
        norms = np.linalg.norm(v,axis=1)
        if float(norms.mean()) < p['minimum_side_speed']:
            return False
        ratio = float(np.linalg.norm(v[1]-v[0])/(norms.sum()+2*p.get('motion_noise',0.)+1e-9))
        return ratio <= p['max_motion_ratio']

    candidates = []
    for j in range(window,len(pts)-window):
        segment=pts[j-window:j+window+1]
        if np.max(np.diff(segment[:,0])) > p['max_missing_gap']:
            continue
        left,right=pts[j-window:j+1],pts[j:j+window+1]
        change=velocity(left,2)-velocity(right,2)
        if change < p['min_velocity_drop']:
            continue
        before_x,after_x=velocity(left,1),velocity(right,1)
        if before_x*after_x<0 and min(abs(before_x),abs(after_x))>p['racket_reversal_speed']:
            continue
        if not continuous(left) or not continuous(right):
            continue
        f,x,y,_=pts[j]
        candidates.append((change,int(f),float(x),float(y)))
    chosen=[]
    for strength,f,x,y in sorted(candidates,key=lambda c:(-c[0],c[1])):
        if all(abs(f-prev[0])>=p['min_gap_frames'] for prev in chosen):
            chosen.append((f,x,y))
    return sorted(chosen)
