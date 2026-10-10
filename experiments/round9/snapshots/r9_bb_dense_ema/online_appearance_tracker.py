"""Visual appearance assists local geometric matching without any label lookup."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .sequence_tracker import GeometryTracker
from .tracker import _iou,_center_cost

class OnlineAppearanceTracker(GeometryTracker):
    def __init__(self,appearance_weight=.25,pair_threshold=.5186741948127747,**kwargs):
        super().__init__(**kwargs)
        self.weight=appearance_weight;self.threshold=pair_threshold
        self.features={};self.current=None
    def _associate(self,dets,det_idx,trk_idx,iou_th,allow_center=False):
        if not det_idx or not trk_idx:return {}
        boxes=dets[det_idx,:4];pred=np.stack([self.tracks[t].box for t in trk_idx])
        iou=_iou(boxes,pred);distance=_center_cost(boxes,pred)
        allowed=iou>=iou_th
        cost=np.where(allowed,1-iou,1e6)
        if self.rescue or allow_center:
            allowed|=distance<=self.max_center
            cost=np.minimum(cost,distance)
        if self.current is not None and self.weight>0:
            visible=np.linalg.norm(self.current[det_idx],axis=1)>0
            for col,t in enumerate(trk_idx):
                old=self.features.get(self.tracks[t].tid)
                if old is None:continue
                similarity=self.current[det_idx]@old
                # Appearance can rescue short displacement, but cannot teleport a player.
                extra=visible&(similarity>=self.threshold)&(distance[:,col]<=1.5)
                allowed[:,col]|=extra
                spatial=np.minimum(1-iou[:,col],distance[:,col])
                cost[:,col]=np.where(visible,(1-self.weight)*spatial+self.weight*(1-similarity),cost[:,col])
        cost=np.where(allowed,cost,1e6);a,b=linear_sum_assignment(cost)
        return {det_idx[i]:trk_idx[j] for i,j in zip(a,b) if cost[i,j]<1e6}
    def update(self,dets,appearance=None):
        self.current=appearance
        result=super().update(dets)
        if appearance is not None and len(dets):
            for track in self.tracks:
                if track.time_since_update!=1:continue
                overlap=_iou(track.box[None],dets[:,:4])[0];index=int(np.argmax(overlap))
                if overlap[index]<.99 or np.linalg.norm(appearance[index])==0:continue
                old=self.features.get(track.tid)
                vector=appearance[index] if old is None else .9219544457292888*old+.07804555427071125*appearance[index]
                self.features[track.tid]=vector/max(np.linalg.norm(vector),1e-9)
        alive={t.tid for t in self.tracks};self.features={k:v for k,v in self.features.items() if k in alive}
        self.current=None
        return result
