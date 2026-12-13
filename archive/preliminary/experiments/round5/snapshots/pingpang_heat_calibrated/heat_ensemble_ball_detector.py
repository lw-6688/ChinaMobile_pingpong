"""Merge original and inverse-reflected heatmaps before temporal gap completion."""
import numpy as np
from .ball_vote_detector import VotingBallDetector,fuse
class HeatEnsembleBallDetector(VotingBallDetector):
 def __init__(self,*args,mode=None,**kwargs):self.combine_mode='mean';self.score_threshold=.7;super().__init__(*args,mode='gap_fill',**kwargs)
 def detect(self,frame_rgb,orig_w,orig_h):
  self.frame+=1;self.width=orig_w;self.height=orig_h
  self._buf.append(self._normalize(frame_rgb));self._buf=self._buf[-3:]
  np.concatenate(self._buf,axis=0,out=self._input_buffer[0]);original=self._infer(self._input_buffer)[0].copy()
  np.copyto(self._input_buffer,self._input_buffer[...,::-1].copy());reflected=self._infer(self._input_buffer)[0][...,::-1].copy()
  merged=(original+reflected)*.5 if self.combine_mode=='mean' else np.sqrt(np.maximum(original*reflected,0))
  merged=merged*(.7/self.score_threshold)
  for channel in range(3):
   fid=self.frame-2+channel
   if fid>=0:self.pending.setdefault(fid,{})[channel]=merged[channel]
  fid=self.frame-2
  if fid<0:return None
  point=fuse(self.pending.pop(fid),orig_w,orig_h,'gap_fill')
  if point is not None:point['frame_id']=fid
  return point
