"""Bounded changes around the incumbent, calibrated on official training holdouts."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,json,sys,hashlib,zipfile,numpy as np
from scipy.optimize import linear_sum_assignment
ap=argparse.ArgumentParser();ap.add_argument('--source-data',type=Path,required=True);ap.add_argument('--pingpang-archive',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
repo=Path(__file__).resolve().parents[2];data=args.source_data;out=args.output;out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'participant/basketball'))
from participant import robust_sequence_tracker as module
rows=[json.loads(x) for x in (data/'reid_crops_highres/samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
features=np.load(data/'round5/basketball/held_out_half_features.npz')['half']
options=json.loads((repo/'participant/basketball/participant/configs/sequence.json').read_text(encoding='utf-8'))
def pool(fraction):
 def apply(selected):
  if len(selected)<2:return None
  matrix=np.stack([p[1] for p in selected]);center=matrix.mean(0);center/=max(np.linalg.norm(center),1e-9)
  keep=max(2,int(np.ceil(fraction*len(matrix))))
  subset=np.argsort(-(matrix@center),kind='stable')[:keep]
  vector=matrix[subset].mean(0);return vector/max(np.linalg.norm(vector),1e-9)
 return apply
groups=defaultdict(list);videos=defaultdict(list)
for i,r in enumerate(rows):groups[(r['video_id'],r['track_id'],r['frame_id']//100)].append(i);videos[r['video_id']].append(i)
calibrations={}
for fraction in [.75,.70,.80]:
 pooled=pool(fraction);tracks=defaultdict(list)
 for (vid,identity,_),inds in groups.items():
  if len(inds)<2:continue
  tracks[vid].append((identity,min(rows[i]['frame_id'] for i in inds),max(rows[i]['frame_id'] for i in inds),pooled([(rows[i]['frame_id'],features[i]) for i in inds])))
 pos=[];neg=[]
 for clips in tracks.values():
  matrix=np.stack([r[3] for r in clips]);similarity=matrix@matrix.T
  for i,a in enumerate(clips):
   for j,b in enumerate(clips):
    if a[2]>=b[1] or b[1]-a[2]>300:continue
    (pos if a[0]==b[0] else neg).append(float(similarity[i,j]))
 threshold=float(np.quantile(neg,.99));positive=float(np.mean(np.array(pos)>=threshold))
 calibrations[str(fraction)]={'appearance_threshold':threshold,'positive_accept':positive,'false_accept':float(np.mean(np.array(neg)>=threshold)),'positive_pairs':len(pos),'negative_pairs':len(neg)}
assert abs(calibrations['0.75']['appearance_threshold']-options['appearance_threshold'])<1e-6
selected=max([.70,.80],key=lambda f:calibrations[str(f)]['positive_accept'])
variants={'baseline':(1.,.75),'geometry_025':(.975,.75),'geometry_05':(.95,.75),'pool_small':(1.,selected)}
validation={}
for name,(weight,fraction) in variants.items():
 module.robust_pool=pool(fraction);opts={**options,'online_weight':weight,'appearance_threshold':calibrations[str(fraction)]['appearance_threshold']}
 correct=total=0
 for vid,inds in videos.items():
  frames=np.array([rows[i]['frame_id'] for i in inds]);boxes=np.array([rows[i]['bbox']+[1.] for i in inds],np.float32)
  probability=np.ones(int(frames.max())+1,np.float32)
  for f in np.unique(frames):probability[max(0,f-5):min(len(probability),f+6)]=0
  tracked,_=module.track_sequence(frames,boxes,features[inds],probability,opts)
  truth=defaultdict(list)
  for i in inds:truth[rows[i]['frame_id']].append(i)
  pairs=Counter()
  for row in tracked:
   candidates=truth[row['frame_id']];i=min(candidates,key=lambda i:np.linalg.norm(np.array(rows[i]['bbox'])-row['bbox']))
   assert np.max(np.abs(np.array(rows[i]['bbox'])-row['bbox']))<1e-3
   pairs[(row['track_id'],rows[i]['track_id'])]+=1
  pids=sorted({a for a,b in pairs});gids=sorted({b for a,b in pairs})
  contingency=np.array([[pairs[(a,b)] for b in gids] for a in pids]);a,b=linear_sum_assignment(-contingency)
  correct+=int(contingency[a,b].sum());total+=int(contingency.sum())
 validation[name]={'correct_identity_rows':correct,'returned_rows':total,'identity_accuracy':correct/max(total,1),'online_weight':weight,'pool_keep_fraction':fraction,'appearance_threshold':opts['appearance_threshold']}
 print('SOURCE_SMALL_CHANGE_VALIDATION',name,json.dumps(validation[name]),flush=True)
assert validation['baseline']['correct_identity_rows']==6018 and validation['baseline']['returned_rows']==6878
# Recompute nearby flight tolerances from the same held-out annotations.
plan=json.loads((data/'pingpang_training_split.json').read_text(encoding='utf-8'));ratios=[];residuals=[];radii=[]
with zipfile.ZipFile(args.pingpang_archive) as archive:
 names={name.replace('\\','/'):name for name in archive.namelist()}
 for video in plan['videos']:
  if video['split']!='val':continue
  key=video['annotation_path'];assert key in names,key
  ann=json.loads(archive.read(names[key]));scale=1920/video['width'];points={}
  for frame in ann['frames']:
   boxes=[b for item in frame['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']]
   if len(boxes)!=1:continue
   x1,y1,x2,y2=boxes[0];points[frame['frame_id']]=np.array([(x1+x2)/2,(y1+y2)/2])*scale;radii.append(max(x2-x1,y2-y1)*scale/2)
  radius=4.890000000000029
  t=np.arange(4,dtype=float);a=np.stack([np.ones(4),t,t*t],axis=1);project=a@np.linalg.pinv(a)
  for f in sorted(points):
   if f-1 in points and f+1 in points:
    left,right=points[f]-points[f-1],points[f+1]-points[f]
    ratios.append(float(np.linalg.norm(right-left)/(np.linalg.norm(left)+np.linalg.norm(right)+2*radius)))
   if all(f+j in points for j in range(4)):
    xy=np.stack([points[f+j] for j in range(4)]);residuals.append(float(np.linalg.norm(xy-project@xy,axis=1).max()))
pp={'motion_ratio':{str(q):float(np.quantile(ratios,q)) for q in [.945,.9475,.95,.9525,.955]},'flight_residual':{str(q):float(np.quantile(residuals,q)) for q in [.945,.9475,.95,.9525,.955]},'annotated_windows':len(residuals),'annotated_motion_triples':len(ratios),'source':'28 official training holdout clips; geometry only, no contact labels'}
assert abs(pp['flight_residual']['0.95']-6.012259262698507)<1e-6
assert abs(pp['motion_ratio']['0.95']-.48149980057058467)<1e-6
result={'source':'official training holdouts only; public unused for all parameter calibration','change_bound':'online geometry weight <=5%; pool fraction change5 percentage points; flight/motion quantile change0.5 percentage points',
 'basketball_calibration':calibrations,'basketball_source_validation':validation,'selected_alternate_pool_fraction':selected,'pingpang_calibration':pp}
(out/'source_research.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('SMALL_CHANGE_RESEARCH_COMPLETE',json.dumps(pp),flush=True)
