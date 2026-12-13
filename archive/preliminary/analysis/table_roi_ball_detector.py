"""Higher-compute ball completion: original, reflected, and detected-table ROI views."""
import numpy as np
from .ball_detector import BallDetector,IN_H,IN_W
from .ball_vote_detector import centroid

def combine(points,width):
    middle=points.get(1)
    if middle is not None and middle['conf']>=.75:return middle
    values=[p for p in points.values() if p is not None];best=[]
    for anchor in values:
        cluster=[p for p in values if np.hypot(p['x']-anchor['x'],p['y']-anchor['y'])<=8*width/IN_W]
        if (len(cluster),sum(p['conf'] for p in cluster))>(len(best),sum(p['conf'] for p in best)):best=cluster
    if len(best)>=2:
        mass=sum(p['conf'] for p in best)
        result={'x':sum(p['x']*p['conf'] for p in best)/mass,'y':sum(p['y']*p['conf'] for p in best)/mass,'conf':max(p['conf'] for p in best)}
        if middle is not None:
            if np.hypot(result['x']-middle['x'],result['y']-middle['y'])<=8*width/IN_W:return {**middle,'conf':max(middle['conf'],result['conf'])}
            return middle
        return result
    return middle

class TableRoiBallDetector(BallDetector):
    def __init__(self,*args,mode=None,**kwargs):super().__init__(*args,**kwargs)
    def reset(self):
        super().reset();self.frame=-1;self.pending={};self.rgb=[];self.table_box=None;self.width=self.height=None;self.last_completed=None
    def detect(self,frame_rgb,orig_w,orig_h):
        self.frame+=1;self.width=orig_w;self.height=orig_h
        self._buf.append(self._normalize(frame_rgb));self._buf=self._buf[-3:]
        self.rgb.append(frame_rgb.copy());self.rgb=self.rgb[-3:]
        np.concatenate(self._buf,axis=0,out=self._input_buffer[0])
        heat=self._infer(self._input_buffer)[0].copy()
        np.copyto(self._input_buffer,self._input_buffer[...,::-1].copy())
        reflected=self._infer(self._input_buffer)[0][...,::-1].copy()
        for channel in range(3):
            fid=self.frame-2+channel
            if fid<0:continue
            self.pending.setdefault(fid,{})[channel]=centroid(heat[channel],orig_w,orig_h)
            self.pending[fid][channel+3]=centroid(reflected[channel],orig_w,orig_h)
        if self.table_box is not None:
            b=self.table_box;mx=50+.0351285*orig_w;my=50+.0351285*orig_h
            left,top=max(0,int(b[0]-mx)),max(0,int(b[1]-my))
            right,bottom=min(orig_w,int(b[2]+mx)),min(orig_h,int(b[3]+my))
            if right-left>=32 and bottom-top>=32:
                frames=[np.zeros_like(frame_rgb)]*(3-len(self.rgb))+self.rgb
                np.concatenate([self._normalize(f[top:bottom,left:right]) for f in frames],axis=0,out=self._input_buffer[0])
                zoom=self._infer(self._input_buffer)[0].copy()
                for channel in range(3):
                    fid=self.frame-2+channel
                    if fid<0:continue
                    point=centroid(zoom[channel],right-left,bottom-top)
                    if point is not None:point={**point,'x':point['x']+left,'y':point['y']+top}
                    self.pending.setdefault(fid,{})[channel+6]=point
        fid=self.frame-2
        if fid<0:return None
        points=self.pending.pop(fid);self.last_completed=(fid,points)
        point=combine(points,orig_w)
        return {'frame_id':fid,**point} if point is not None else None
    def flush(self):
        result=[]
        for fid,points in sorted(self.pending.items()):
            point=combine(points,self.width)
            if point is not None:result.append({'frame_id':fid,**point})
        self.pending={};return result
