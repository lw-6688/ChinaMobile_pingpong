"""Compare heatmap fusion on official source-isolated clips; labels are scoring only."""
from pathlib import Path
import sys,json,time,cv2,numpy as np
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/pingpang')
from core.trt import load_or_build
from round5_pp_heat_mean.runtime import BufferedTrtInfer
from round5_pp_heat_mean.ball_detector import BallDetector
from round5_pp_heat_mean.ball_vote_detector import fuse
root=Path('/participant/codex_pp');raw=Path('/root/pp_train_data');out=root/'round5'
plan=json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'))
model,_=load_or_build('/participant/pingpang/participant/weights/ball.onnx','/participant/out_selftest/pingpang/trt_cache',input_name='input',shape=(1,9,288,512),log=print)
infer=BufferedTrtInfer(model);counts={k:{'tp':0,'fp':0,'fn':0} for k in ['point_votes','mean_0.55','mean_0.60','mean_0.65','mean_0.70']};start=time.monotonic();cv2.setNumThreads(1)
for video in plan['videos']:
 if video['split']!='val':continue
 annotation=json.loads((raw/video['annotation_path'].removeprefix('pp_train_data/')).read_text(encoding='utf-8'))
 truth={f['frame_id']:[b for item in f['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']] for f in annotation['frames']}
 w,h=video['width'],video['height'];blank=BallDetector._normalize(np.zeros((288,512,3),np.uint8));buf=[blank,blank];pending={};fid=0
 cap=cv2.VideoCapture(str(raw/video['video_path']));assert cap.isOpened()
 def score(frame,votes):
  if frame not in truth:return
  boxes=truth[frame]
  for key,c in counts.items():
   point=fuse(votes[key],w,h,'gap_fill')
   if point is None:c['fn']+=bool(boxes);continue
   distance=min((np.hypot(point['x']-(b[0]+b[2])/2,point['y']-(b[1]+b[3])/2) for b in boxes),default=float('inf'))
   if distance<=50*w/1920:c['tp']+=1
   else:c['fp']+=1;c['fn']+=bool(boxes)
 while True:
  ok,image=cap.read()
  if not ok:break
  buf.append(BallDetector._normalize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)));buf=buf[-3:]
  np.concatenate(buf,axis=0,out=infer.input_array[0]);original=infer(infer.input_array)[0].copy()
  np.copyto(infer.input_array,infer.input_array[...,::-1].copy());reflected=infer(infer.input_array)[0][...,::-1].copy()
  mean=(original+reflected)*.5;geometric=np.sqrt(np.maximum(original*reflected,0))
  for channel in range(3):
   frame=fid-2+channel
   if frame<0:continue
   votes=pending.setdefault(frame,{k:{} for k in counts})
   votes['point_votes'][channel]=original[channel];votes['point_votes'][channel+3]=reflected[channel]
   for threshold in [.55,.60,.65,.70]:votes[f'mean_{threshold:.2f}'][channel]=mean[channel]*(.7/threshold)
  if fid>=2:score(fid-2,pending.pop(fid-2))
  fid+=1
 cap.release()
 for frame,votes in sorted(pending.items()):score(frame,votes)
 assert fid==video['n_frames'];print('HEAT_FUSION_SOURCE_VIDEO',video['video_id'],flush=True)
for c in counts.values():c['f1']=2*c['tp']/max(2*c['tp']+c['fp']+c['fn'],1)
assert counts['point_votes']['tp']==2689 and counts['point_votes']['fp']==93,'Temporal alignment does not reproduce reference'
record={'source':'28 official source-disjoint clips; public GT unused','metrics':counts,'seconds':time.monotonic()-start,'score_type':'ball detection, not contact-event competition score'}
(out/'calibrated_heat_validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('HEAT_THRESHOLD_SOURCE_CALIBRATION',json.dumps(record),flush=True)

import shutil
best=max([k for k in counts if k.startswith('mean_')],key=lambda k:(counts[k]['f1'],-counts[k]['fp'],float(k.split('_')[1])))
threshold=float(best.split('_')[1]);record['selected_threshold']=threshold;record['selection_rule']='maximize ball-center F1 on 28 source-disjoint official training clips; tie by fewer FP then higher threshold'
(out/'calibrated_heat_validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
candidate=Path('/participant/round5_pp_calibrated');assert not candidate.exists();shutil.copytree('/participant/round5_pp_heat_mean',candidate,ignore=shutil.ignore_patterns('__pycache__'))
p=candidate/'heat_ensemble_ball_detector.py';s=p.read_text(encoding='utf-8').replace("self.combine_mode='mean'","self.combine_mode='mean';self.score_threshold=.7").replace('for channel in range(3):','merged=merged*(.7/self.score_threshold)\n  for channel in range(3):');p.write_text(s,encoding='utf-8')
p=candidate/'configs/heat.json';p.write_text(json.dumps({'score_threshold':threshold,'source':'28 source-disjoint official training clips; public unused'},indent=2),encoding='utf-8')
p=candidate/'solution.py';s=p.read_text(encoding='utf-8').replace('        self.detector.detect(np.zeros',"        self.detector.score_threshold=float(json.loads((Path(__file__).resolve().parent/'configs/heat.json').read_text(encoding='utf-8'))['score_threshold'])\n        self.detector.detect(np.zeros").replace('original_reflected_heat_mean_then_temporal_gap_fill','mean_heat_with_source_calibrated_threshold');p.write_text(s,encoding='utf-8')
print('CALIBRATED_MEAN_HEAT_THRESHOLD_SELECTED',threshold,counts[best],flush=True)
