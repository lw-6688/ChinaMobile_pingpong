"""Calibrate alternate appearance pooling on held-out official training games."""
from pathlib import Path
from collections import defaultdict
import json,sys,argparse,numpy as np
ap=argparse.ArgumentParser();ap.add_argument('--source-data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
base=args.source_data
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'participant/basketball'))
from participant.robust_sequence_tracker import robust_pool
rows=[json.loads(x) for x in (base/'reid_crops_highres/samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
encoded=np.load(base/'round5/basketball/held_out_half_features.npz')
reports={}
for model in ['half','flip']:
 features=encoded[model]
 groups=defaultdict(list)
 for i,r in enumerate(rows):groups[(r['video_id'],r['track_id'],r['frame_id']//100)].append(i)
 tracks=defaultdict(list)
 for (vid,identity,_),inds in groups.items():
  if len(inds)<2:continue
  f=robust_pool([(rows[i]['frame_id'],features[i]) for i in inds])
  tracks[vid].append((identity,min(rows[i]['frame_id'] for i in inds),max(rows[i]['frame_id'] for i in inds),f))
 pos=[];neg=[]
 for clips in tracks.values():
  matrix=np.stack([r[3] for r in clips]);sim=matrix@matrix.T
  for i,a in enumerate(clips):
   for j,b in enumerate(clips):
    if a[2]>=b[1] or b[1]-a[2]>300:continue
    (pos if a[0]==b[0] else neg).append(float(sim[i,j]))
 threshold=float(np.quantile(neg,.99))
 reports[model]={'appearance_threshold':threshold,'negative_pairs':len(neg),'positive_pairs':len(pos),'positive_accept':float(np.mean(np.array(pos)>=threshold)),'false_accept':float(np.mean(np.array(neg)>=threshold))}
assert abs(reports['half']['appearance_threshold']-.6724333316087723)<1e-6
result={'source':'7230 validation crops, six held-out official training games; no public annotations used for threshold selection','pooling_frames':100,'negative_quantile':.99,'models':reports}
out=args.output;out.mkdir(parents=True,exist_ok=True)
(out/'source_identity_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
