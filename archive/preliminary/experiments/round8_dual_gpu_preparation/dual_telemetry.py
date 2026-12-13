"""Measure rolling processing throughput without changing protected runners."""
from collections import deque
from pathlib import Path
import importlib,json,os,time
module,name=os.environ['DUAL_TARGET'].split(':')
Base=getattr(importlib.import_module(module),name)

class Solution(Base):
 def prepare(self,context):
  super().prepare(context)
  self._timing_path=Path(context.output_dir)/'per_frame_timing.jsonl'
  self._timing_path.write_text('',encoding='utf-8')
 def reset(self,meta):
  super().reset(meta)
  self._timing_rows=[];self._timing_window=deque();self._timing_window_sec=0.
  self._timing_last=time.perf_counter()
 def process_frame(self,frame,meta):
  start=time.perf_counter();result=super().process_frame(frame,meta);end=time.perf_counter()
  interval=end-self._timing_last;self._timing_last=end
  self._timing_window.append(interval);self._timing_window_sec+=interval
  while len(self._timing_window)>1 and self._timing_window_sec-self._timing_window[0]>=1.:
   self._timing_window_sec-=self._timing_window.popleft()
  self._timing_rows.append({'video_id':meta['video_id'],'frame_id':meta['frame_id'],
   'rolling_processing_fps':len(self._timing_window)/max(self._timing_window_sec,1e-9),
   'process_call_sec':end-start,'frame_interval_sec':interval})
  return result
 def finish_video(self,meta):
  start=time.perf_counter();result=super().finish_video(meta);elapsed=time.perf_counter()-start
  with self._timing_path.open('a',encoding='utf-8') as out:
   for row in self._timing_rows:out.write(json.dumps(row,ensure_ascii=False)+'\n')
   out.write(json.dumps({'video_id':meta.video_id,'finish_video_sec':elapsed},ensure_ascii=False)+'\n')
  return result
