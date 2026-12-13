"""Validate scene-aware association on clean boxes from held-out training games."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/participant')
from round6_bb_capture.sequence_tracker import track_sequence as baseline
from round6_bb_clock.scene_sequence_tracker import track_sequence as improved
root=Path('/participant/codex_bb');out=root/'round6'
rows=[json.loads(x) for x in (root/'reid_crops_highres/samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
features=np.load(root/'round5/held_out_half_features.npz')['half'];assert len(features)==len(rows)
videos=defaultdict(list)
for i,r in enumerate(rows):videos[r['video_id']].append(i)
results={}
for mode in ['baseline','clock','reset']:
 opts=json.loads((Path('/participant/round6_bb_capture')/'configs/sequence.json').read_text(encoding='utf-8'))
 opts.update(active_time_stitch=mode!='baseline',reset_after_pause=mode=='reset')
 correct=total=0
 for vid,inds in videos.items():
  frames=np.array([rows[i]['frame_id'] for i in inds]);boxes=np.array([rows[i]['bbox']+[1.] for i in inds],np.float32)
  probability=np.ones(int(frames.max())+1,np.float32)
  for f in np.unique(frames):probability[max(0,f-5):min(len(probability),f+6)]=0
  tracked,_=(baseline if mode=='baseline' else improved)(frames,boxes,features[inds],probability,opts)
  truth_by_frame=defaultdict(list)
  for i in inds:truth_by_frame[rows[i]['frame_id']].append(i)
  pairs=Counter()
  for row in tracked:
   candidates=truth_by_frame[row['frame_id']];i=min(candidates,key=lambda i:np.linalg.norm(np.array(rows[i]['bbox'])-row['bbox']))
   assert np.max(np.abs(np.array(rows[i]['bbox'])-row['bbox']))<1e-3
   pairs[(row['track_id'],rows[i]['track_id'])]+=1
  pids=sorted({p[0] for p in pairs});gids=sorted({p[1] for p in pairs})
  contingency=np.array([[pairs[(a,b)] for b in gids] for a in pids]);a,b=linear_sum_assignment(-contingency)
  correct+=int(contingency[a,b].sum());total+=int(contingency.sum())
 results[mode]={'correct_identity_rows':correct,'returned_rows':total,'identity_accuracy':correct/max(total,1)}
 print('SOURCE_SCENE_CLOCK_VALIDATED',mode,results[mode],flush=True)
record={'source':'7230 clean annotated crops from 6 source-disjoint official training games; public unused','scene_clock':'approximate game coverage from sampled annotated frames plus/minus 5; no detector-error claim','sampling_step':10,'methods':results,'thresholds':'reuse held-out 1% false match calibration; no new public-fitted parameters'}
(out/'scene_clock_validation.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
