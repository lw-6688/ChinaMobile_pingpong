"""Calibrate robust tracklet retrieval thresholds on held-out training identities."""
from pathlib import Path
from collections import defaultdict
import sys,json,numpy as np
sys.path.insert(0,'/participant')
from round7_bb_edges.robust_sequence_tracker import robust_pool
root=Path('/participant/codex_bb');out=root/'round7';out.mkdir(exist_ok=True)
rows=[json.loads(x) for x in (root/'reid_crops_highres/samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
encoded=np.load(root/'round5/held_out_half_features.npz')['half'];assert len(encoded)==len(rows)
reports={}
for mode,span in [('edges',50),('global',100)]:
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[(r['video_id'],r['track_id'],r['frame_id']//span)].append(i)
    tracks=defaultdict(list)
    for (vid,identity,_),inds in groups.items():
        if len(inds)<2:continue
        f=robust_pool([(rows[i]['frame_id'],encoded[i]) for i in inds])
        tracks[vid].append((identity,min(rows[i]['frame_id'] for i in inds),max(rows[i]['frame_id'] for i in inds),f))
    pos=[];neg=[]
    for clips in tracks.values():
        matrix=np.stack([r[3] for r in clips]);sim=matrix@matrix.T
        for i,a in enumerate(clips):
            for j,b in enumerate(clips):
                if a[2]>=b[1] or b[1]-a[2]>300:continue
                (pos if a[0]==b[0] else neg).append(float(sim[i,j]))
    threshold=float(np.quantile(neg,.99))
    reports[mode]={'pooling_frames':span,'appearance_threshold':threshold,'negative_pairs':len(neg),'positive_pairs':len(pos),
                   'positive_accept':float(np.mean(np.array(pos)>=threshold)),'false_accept':float(np.mean(np.array(neg)>=threshold))}
    p=Path('/participant')/('round7_bb_'+mode)/'configs/sequence.json';opts=json.loads(p.read_text())
    opts.update(appearance_threshold=threshold,global_pool=mode=='global');p.write_text(json.dumps(opts,indent=2),encoding='utf-8')
report={'source':'7230 crops from 6 held-out official training games; public unused',
        'pooling':'retain central 75% appearances, at least 2 vectors; normalized mean','modes':reports}
(out/'robust_identity_calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('ROBUST_IDENTITY_SOURCE_CALIBRATION',json.dumps(report),flush=True)
