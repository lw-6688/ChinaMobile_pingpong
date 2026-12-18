"""Verify weak ball observations with a third detected-table view on GPU1."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .table_roi_ball_detector import TableRoiBallDetector,combine
from .ball_vote_detector import centroid

class DualRoiBallDetector(TableRoiBallDetector):
 def __init__(self,*args,reflected_infer,weak_only=True,**kwargs):
  super().__init__(*args,**kwargs);self.reflected_infer=reflected_infer;self.weak_only=weak_only
  self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='roi_reflection_gpu1')
 def _gpu1(self,array):
  import torch
  with torch.cuda.device(1):return self.reflected_infer(array)[0].copy()
 def _combine(self,points,width):
  original={k:v for k,v in points.items() if k<6}
  baseline=combine(original,width)
  return baseline if baseline is not None else combine(points,width)
 def detect(self,frame_rgb,orig_w,orig_h):
  self.frame+=1;self.width=orig_w;self.height=orig_h
  self._buf.append(self._normalize(frame_rgb));self._buf=self._buf[-3:]
  self.rgb.append(frame_rgb.copy());self.rgb=self.rgb[-3:]
  np.concatenate(self._buf,axis=0,out=self._input_buffer[0])
  future=self.pool.submit(self._gpu1,np.ascontiguousarray(self._input_buffer[...,::-1]))
  heat=self._infer(self._input_buffer)[0].copy();reflected=future.result()[...,::-1]
  for channel in range(3):
   fid=self.frame-2+channel
   if fid<0:continue
   self.pending.setdefault(fid,{})[channel]=centroid(heat[channel],orig_w,orig_h)
   self.pending[fid][channel+3]=centroid(reflected[channel],orig_w,orig_h)
  target=self.frame-2;middle=self.pending.get(target,{}).get(1)
  need_roi=target>=0 and self._combine(self.pending.get(target,{}),orig_w) is None
  if self.table_box is not None and need_roi:
   b=self.table_box;mx=50+.0351285*orig_w;my=50+.0351285*orig_h
   left,top=max(0,int(b[0]-mx)),max(0,int(b[1]-my));right,bottom=min(orig_w,int(b[2]+mx)),min(orig_h,int(b[3]+my))
   if right-left>=32 and bottom-top>=32:
    frames=[np.zeros_like(frame_rgb)]*(3-len(self.rgb))+self.rgb
    crop=np.concatenate([self._normalize(f[top:bottom,left:right]) for f in frames],axis=0)[None]
    zoom=self.pool.submit(self._gpu1,np.ascontiguousarray(crop)).result()
    for channel in range(3):
     fid=self.frame-2+channel
     if fid<0:continue
     point=centroid(zoom[channel],right-left,bottom-top)
     if point is not None:point={**point,'x':point['x']+left,'y':point['y']+top}
     self.pending.setdefault(fid,{})[channel+6]=point
  if target<0:return None
  points=self.pending.pop(target);self.last_completed=(target,points);point=self._combine(points,orig_w)
  return {'frame_id':target,**point} if point is not None else None

 def flush(self):
  result=[]
  for fid,points in sorted(self.pending.items()):
   point=self._combine(points,self.width)
   if point is not None:result.append({'frame_id':fid,**point})
  self.pending={};return result
