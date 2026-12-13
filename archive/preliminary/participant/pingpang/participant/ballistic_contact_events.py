"""Recover noisy contact candidates only when longer flight segments support them."""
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

    def flight(side):
        if len(side) != p['flight_points'] or np.max(np.diff(side[:,0])) > p['max_missing_gap']:
            return False
        duration = side[-1,0] - side[0,0]
        if np.linalg.norm(side[-1,1:3]-side[0,1:3])/duration < p['minimum_side_speed']:
            return False
        t = side[:,0]-side[0,0]
        a = np.stack([np.ones(len(side)),t,t*t],axis=1)
        fit = a @ np.linalg.lstsq(a,side[:,1:3],rcond=None)[0]
        residual = float(np.linalg.norm(side[:,1:3]-fit,axis=1).max())
        return residual <= p['flight_residual']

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
        if before_x*after_x<0 and min(abs(before_x),abs(after_x))>p['racket_reversal_speed'] and (not p.get('vertical_impulse_gate',False) or abs(before_x-after_x)>change):
            continue
        n = int(p['flight_points'])
        longer_left = pts[max(0,j-n+1):j+1]
        longer_right = pts[j:j+n]
        left_ok = continuous(left) or flight(longer_left)
        right_ok = continuous(right) or flight(longer_right)
        if p.get('require_long_flight',False):
            left_ok,right_ok = flight(longer_left),flight(longer_right)
        if not left_ok or not right_ok:
            continue
        f,x,y,_=pts[j]
        candidates.append((change,int(f),float(x),float(y)))
    chosen=[]
    for strength,f,x,y in sorted(candidates,key=lambda c:(-c[0],c[1])):
        if all(abs(f-prev[0])>=p['min_gap_frames'] for prev in chosen):
            chosen.append((f,x,y))
    return sorted(chosen)
