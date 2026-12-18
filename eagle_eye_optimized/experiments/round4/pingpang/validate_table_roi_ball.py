"""Compare the higher-compute ROI method on source-disjoint official training clips."""
from pathlib import Path
import sys,json,time,cv2,numpy as np
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/pingpang')
from core.trt import load_or_build
from round4_pp_table_roi.runtime import BufferedTrtInfer
from round4_pp_table_roi.table_roi_ball_detector import TableRoiBallDetector,combine
from round4_pp_table_roi.table_locator import TableLocator
root=Path('/participant/codex_pp');raw=Path('/root/pp_train_data');out=root/'round4'
plan=json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'))
model,_=load_or_build('/participant/pingpang/participant/weights/ball.onnx','/participant/out_selftest/pingpang/trt_cache',input_name='input',shape=(1,9,288,512),log=print)
infer=BufferedTrtInfer(model);table=TableLocator('/participant/pingpang/participant/weights/table.onnx')
counts={k:{'tp':0,'fp':0,'fn':0,'distance_sum':0.} for k in ['original_and_reflected','with_table_roi']}
start=time.monotonic();cv2.setNumThreads(1)
for video in plan['videos']:
 if video['split']!='val':continue
 annotation=json.loads((raw/video['annotation_path'].removeprefix('pp_train_data/')).read_text(encoding='utf-8'))
 truth={f['frame_id']:[b for item in f['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']] for f in annotation['frames']}
 w,h=video['width'],video['height'];detector=TableRoiBallDetector(infer,Path('/participant/pingpang/participant/weights/ball.onnx'),input_buffer=infer.input_array)
 cap=cv2.VideoCapture(str(raw/video['video_path']));assert cap.isOpened();fid=0
 def score(frame,points):
  if frame not in truth:return
  boxes=truth[frame]
  for key,value in counts.items():
   votes={k:p for k,p in points.items() if k<6} if key=='original_and_reflected' else points
   point=combine(votes,w)
   if point is None:value['fn']+=bool(boxes);continue
   distance=min((np.hypot(point['x']-(b[0]+b[2])/2,point['y']-(b[1]+b[3])/2) for b in boxes),default=float('inf'))
   if distance<=50*w/1920:value['tp']+=1;value['distance_sum']+=float(distance)*1920/w
   else:value['fp']+=1;value['fn']+=bool(boxes)
 while True:
  ok,image=cap.read()
  if not ok:break
  rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
  if fid%15==0:
   box=table.locate(rgb)
   if box is not None:detector.table_box=box
  detector.detect(rgb,w,h)
  if detector.last_completed is not None:score(*detector.last_completed)
  fid+=1
 cap.release()
 for frame,points in sorted(detector.pending.items()):score(frame,points)
 assert fid==video['n_frames'];print('TABLE_ROI_SOURCE_VIDEO_VALIDATED',video['video_id'],flush=True)
for c in counts.values():
 c['precision']=c['tp']/max(c['tp']+c['fp'],1);c['recall']=c['tp']/max(c['tp']+c['fn'],1);c['f1']=2*c['tp']/max(2*c['tp']+c['fp']+c['fn'],1)
 c['mean_error_1080_scale']=c.pop('distance_sum')/max(c['tp'],1)
assert counts['original_and_reflected']['tp']==2689 and counts['original_and_reflected']['fp']==93,'Temporal alignment no longer reproduces reference'
record={'source':'28 official source-disjoint clips; no public GT training','metrics':counts,'seconds':time.monotonic()-start,'score_type':'ball-center detection, not contact-event competition score'}
(out/'table_roi_validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('TABLE_ROI_BALL_HELD_OUT_RESULT',json.dumps(record),flush=True)
