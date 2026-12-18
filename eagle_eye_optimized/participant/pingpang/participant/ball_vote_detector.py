"""Fuse correctly aligned outputs from overlapping three-frame windows."""
import numpy as np
from .ball_detector import BallDetector,IN_H,IN_W,SCORE_TH

def centroid(heat,width,height):
    mask=heat>SCORE_TH
    if not np.any(mask):return None
    ys,xs=np.nonzero(mask)
    # Never average distant peaks into an empty patch. Keep the strongest island.
    if np.ptp(xs)>6 or np.ptp(ys)>6:
        import cv2
        _, labels = cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)
        region = labels[ys,xs]
        keep = region == region[np.argmax(heat[ys,xs])]
        ys,xs=ys[keep],xs[keep]
    weight=heat[ys,xs].astype(np.float64)
    total=weight.sum()
    return dict(x=float(xs@weight/total)*width/heat.shape[1],
                y=float(ys@weight/total)*height/heat.shape[0],conf=float(weight.max()))

def fuse(votes,width,height,mode):
    middle=centroid(votes[1],width,height) if 1 in votes else None
    if mode=='gap_fill' and middle is not None and middle['conf']>=.75:return middle
    if mode=='middle':
        return centroid(votes[1],width,height) if 1 in votes else None
    heat=np.stack(list(votes.values()))
    if mode=='mean':return centroid(heat.mean(0),width,height)
    if mode=='median':return centroid(np.median(heat,axis=0),width,height)
    assert mode in {'consensus','gap_fill'}
    points=[centroid(value,width,height) for value in votes.values()]
    points=[p for p in points if p is not None]
    best=[]
    for anchor in points:
        cluster=[p for p in points if np.hypot(p['x']-anchor['x'],p['y']-anchor['y'])<=8*width/IN_W]
        if (len(cluster),sum(p['conf'] for p in cluster))>(len(best),sum(p['conf'] for p in best)):best=cluster
    if len(best)>=2:
        total=sum(p['conf'] for p in best)
        result={'x':sum(p['x']*p['conf'] for p in best)/total,'y':sum(p['y']*p['conf'] for p in best)/total,'conf':max(p['conf'] for p in best)}
        if mode=='gap_fill' and middle is not None:
            if np.hypot(result['x']-middle['x'],result['y']-middle['y'])<=8*width/IN_W:return {**middle,'conf':max(middle['conf'],result['conf'])}
            return middle
        return result
    return middle

class VotingBallDetector(BallDetector):
    def __init__(self,*args,mode='consensus',**kwargs):
        self.mode=mode;super().__init__(*args,**kwargs)
    def reset(self):
        super().reset();self.pending={};self.frame=-1;self.width=self.height=None
    def detect(self,frame_rgb,orig_w,orig_h):
        self.frame+=1;self.width=orig_w;self.height=orig_h
        self._buf.append(self._normalize(frame_rgb));self._buf=self._buf[-3:]
        np.concatenate(self._buf,axis=0,out=self._input_buffer[0]);heat=self._infer(self._input_buffer)[0]
        assert heat.shape==(3,IN_H,IN_W),'Three-channel time alignment contract changed'
        for channel in range(3):
            fid=self.frame-2+channel
            if fid>=0:self.pending.setdefault(fid,{})[channel]=heat[channel].copy()
        fid=self.frame-2
        if fid<0:return None
        point=fuse(self.pending.pop(fid),orig_w,orig_h,self.mode)
        if point is not None:point['frame_id']=fid
        return point
    def flush(self):
        result=[]
        for fid,votes in sorted(self.pending.items()):
            point=fuse(votes,self.width,self.height,self.mode)
            if point is not None:result.append({'frame_id':fid,**point})
        self.pending={};return result
