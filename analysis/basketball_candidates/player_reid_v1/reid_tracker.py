"""Motion and appearance association; identities and state are local to each video."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .tracker import IoUTracker,_Trk,_iou,_center_cost

class AppearanceTracker(IoUTracker):
    def __init__(self,threshold=.59):
        super().__init__(max_age=150)
        self.threshold=float(threshold);self.features={};self.current=None

    def _associate(self,dets,det_idx,trk_idx,iou_th,allow_center=False):
        if not det_idx or not trk_idx:return {}
        pred=np.stack([self.tracks[t].box for t in trk_idx]);ov=_iou(dets[det_idx,:4],pred)
        cd=_center_cost(dets[det_idx,:4],pred)
        allowed=ov>=iou_th;cost=1-ov
        if allow_center:
            allowed|=cd<=self.max_center;cost=np.minimum(cost,cd)
        if self.current is not None:
            for j,t in enumerate(trk_idx):
                feature=self.features.get(self.tracks[t].tid)
                if feature is None:continue
                sim=self.current[det_idx]@feature
                allowed[:,j]|=(sim>=self.threshold)&(cd[:,j]<=1.5)
                # Avoid a strong visual contradiction, while keeping geometry for pose changes.
                allowed[:,j]&=sim>=.1
                if self.tracks[t].time_since_update>30:allowed[:,j]&=sim>=self.threshold
                cost[:,j]=.6*(1-ov[:,j])+.4*(1-sim)
        else:
            for j,t in enumerate(trk_idx):
                if self.tracks[t].time_since_update>30:allowed[:,j]=False
        cost=np.where(allowed,cost,1e6);r,c=linear_sum_assignment(cost)
        return {det_idx[i]:trk_idx[j] for i,j in zip(r,c) if cost[i,j]<1e6}

    def update(self,dets,features=None):
        if dets.size==0:dets=np.zeros((0,5),np.float32)
        self.current=features
        for t in self.tracks:t.box=t.kf.predict();t.age+=1
        high=[i for i in range(len(dets)) if dets[i,4]>=self.high_th]
        low=[i for i in range(len(dets)) if self.low_th<=dets[i,4]<self.high_th]
        matched={};used=set();all_tracks=list(range(len(self.tracks)))
        for d,t in self._associate(dets,high,all_tracks,self.iou_th_high).items():matched[d]=t;used.add(t)
        for d,t in self._associate(dets,low,[t for t in all_tracks if t not in used],self.iou_th_low,True).items():matched[d]=t;used.add(t)
        if features is not None:
            pending=[d for d in high if d not in matched]
            lost=[t for t in all_tracks if t not in used and self.tracks[t].time_since_update>0 and self.tracks[t].tid in self.features]
            if pending and lost:
                gallery=np.stack([self.features[self.tracks[t].tid] for t in lost]);sim=features[pending]@gallery.T
                best=np.argmax(sim,1);reverse=np.argmax(sim,0)
                for row,col in enumerate(best):
                    second=np.partition(sim[row],-2)[-2] if len(lost)>1 else -1
                    if reverse[col]==row and sim[row,col]>=self.threshold and sim[row,col]-second>=.08:
                        matched[pending[row]]=lost[col];used.add(lost[col])
        for d,t in matched.items():
            trk=self.tracks[t];trk.kf.update(*dets[d,:4]);trk.box=dets[d,:4].astype(np.float64);trk.hits+=1;trk.time_since_update=0
        for d in high:
            if d not in matched:
                self.tracks.append(_Trk(self._next_id,dets[d,:4]));matched[d]=len(self.tracks)-1;self._next_id+=1
        if features is not None:
            for d,t in matched.items():
                tid=self.tracks[t].tid;old=self.features.get(tid)
                f=features[d] if old is None else .85*old+.15*features[d]
                self.features[tid]=f/max(np.linalg.norm(f),1e-9)
        out=[];alive=[]
        for t in self.tracks:
            if t.time_since_update==0 and t.hits>=self.min_hits:out.append((t.tid,t.box))
            t.time_since_update+=1
            if t.time_since_update<=self.max_age:alive.append(t)
            else:self.features.pop(t.tid,None)
        self.tracks=alive;self.current=None
        return out
