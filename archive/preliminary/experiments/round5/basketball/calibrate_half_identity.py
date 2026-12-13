"""Calibrate larger and ensemble identity models using held-out training games only."""
from pathlib import Path
from collections import defaultdict,Counter
import sys,json,time,cv2,numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/participant')
from round5_bb_half2.half_reid_encoder import Encoder
from round5_bb_half2.online_appearance_tracker import OnlineAppearanceTracker
root=Path('/participant/codex_bb');out=root/'round5';data=root/'reid_crops_highres'
rows=[json.loads(x) for x in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
large=Encoder(root/'round5/reid_resnet18_half.onnx',flip=False)
reflected=Encoder(root/'round5/reid_resnet18_half.onnx',flip=True)
features=[[],[]];cv2.setNumThreads(1);start=time.monotonic()
for offset in range(0,len(rows),96):
 images=[]
 for row in rows[offset:offset+96]:
  image=cv2.imread(str(data/row['file']));assert image.shape[:2]==(192,96)
  images.append(image[:,:,::-1].transpose(2,0,1)/np.float32(255))
 for k,model in enumerate([large,reflected]):features[k].append(model.from_batch(images))
features=[np.concatenate(f) for f in features]
np.savez_compressed(out/'held_out_half_features.npz',half=features[0],flip=features[1])
videos=defaultdict(lambda:defaultdict(list))
for i,r in enumerate(rows):videos[r['video_id']][r['frame_id']].append(i)
step=int(np.median([b-a for frames in videos.values() for a,b in zip(sorted(frames),sorted(frames)[1:])]))
reports={}
for mode,encoded in [('half',features[0]),('flip',features[1])]:
 correct=queries=0;positive=[];negative=[];rng=np.random.default_rng(42)
 for frames in videos.values():
  inds=np.array([i for values in frames.values() for i in values]);sim=encoded[inds]@encoded[inds].T
  times=np.array([rows[i]['frame_id'] for i in inds]);ids=np.array([rows[i]['track_id'] for i in inds])
  allowed=np.abs(times[:,None]-times[None,:])>=25;same=ids[:,None]==ids[None,:]
  for k in range(len(inds)):
   p=np.flatnonzero(allowed[k]&same[k]);n=np.flatnonzero(allowed[k]&~same[k])
   if not len(p) or not len(n):continue
   winner=int(np.argmax(np.where(allowed[k],sim[k],-2)));correct+=bool(ids[winner]==ids[k]);queries+=1
   positive.extend(sim[k,rng.choice(p,min(8,len(p)),replace=False)].tolist())
   negative.extend(sim[k,rng.choice(n,min(16,len(n)),replace=False)].tolist())
 retrieval_rank1=correct/max(queries,1)
 threshold=float(np.quantile(negative,.99));pooled=defaultdict(list)
 for i,r in enumerate(rows):pooled[(r['video_id'],r['track_id'],r['frame_id']//50)].append(i)
 tracks=defaultdict(list)
 for (vid,identity,_),inds in pooled.items():
  if len(inds)<2:continue
  f=encoded[inds].mean(0);f/=max(np.linalg.norm(f),1e-9)
  tracks[vid].append((identity,min(rows[i]['frame_id'] for i in inds),max(rows[i]['frame_id'] for i in inds),f))
 negatives=[];positives=[]
 for clips in tracks.values():
  matrix=np.stack([r[3] for r in clips]);sim=matrix@matrix.T
  for i,a in enumerate(clips):
   for j,b in enumerate(clips):
    if a[2]>=b[1] or b[1]-a[2]>300:continue
    (positives if a[0]==b[0] else negatives).append(float(sim[i,j]))
 pooled_threshold=float(np.quantile(negatives,.99));weights={}
 for weight in [0.,.5,.75,1.]:
  total=correct=switch=0
  for frames in videos.values():
   tracker=OnlineAppearanceTracker(appearance_weight=weight,pair_threshold=threshold,rescue=True,high_th=.1,low_th=.1,max_age=max(1,30//step),min_hits=1)
   pairs=Counter();previous={}
   for fid,inds in sorted(frames.items()):
    boxes=np.array([rows[i]['bbox']+[1.] for i in inds],np.float32)
    for tid,box in tracker.update(boxes,encoded[inds]):
     k=int(np.argmin(np.linalg.norm(boxes[:,:4]-box,axis=1)));truth=rows[inds[k]]['track_id']
     assert np.max(np.abs(boxes[k,:4]-box))<1e-3
     pairs[(tid,truth)]+=1
     if truth in previous and previous[truth]!=tid:switch+=1
     previous[truth]=tid
   pids=sorted({p[0] for p in pairs});gids=sorted({p[1] for p in pairs})
   table=np.array([[pairs[(a,b)] for b in gids] for a in pids]);a,b=linear_sum_assignment(-table)
   correct+=int(table[a,b].sum());total+=int(table.sum())
  weights[str(weight)]={'identity_accuracy':correct/total,'identity_switches':switch}
 best=max(weights,key=lambda k:(weights[k]['identity_accuracy'],-weights[k]['identity_switches'],-float(k)))
 reports[mode]={'rank1':retrieval_rank1,'queries':queries,'pair_threshold':threshold,'pair_positive_accept':float(np.mean(np.asarray(positive)>=threshold)),
  'appearance_threshold':pooled_threshold,'pooled_positive_accept':float(np.mean(np.asarray(positives)>=pooled_threshold)),
  'selected_weight':float(best),'weights':weights,'dimension':encoded.shape[1]}
assert reports['half']['rank1']>.90,'Unexpected half precision retrieval regression'
record={'source':'6 held-out official training games; public unused','samples':len(rows),'actual_frame_step':step,
 'clean_box_sparse_validation':True,'modes':reports,'seconds':time.monotonic()-start}
(out/'precision_identity_calibration.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
for candidate,mode in [('round5_bb_half2','half'),('round5_bb_half1','half'),('round5_bb_halfflip','flip')]:
 p=Path('/participant')/candidate/'configs/sequence.json';options=json.loads(p.read_text(encoding='utf-8'))
 options.update(pair_threshold=reports[mode]['pair_threshold'],appearance_threshold=reports[mode]['appearance_threshold'],online_weight=reports[mode]['selected_weight'])
 p.write_text(json.dumps(options,indent=2),encoding='utf-8')
print('HIGHER_CAPACITY_IDENTITY_HELD_OUT_CALIBRATION',json.dumps(record),flush=True)
