"""Calibrate pooled appearance using only held-out official training games."""
from pathlib import Path
from collections import defaultdict
import json,time
import cv2,numpy as np,onnxruntime as ort

ROOT=Path('/participant/codex_bb');data=ROOT/'reid_crops';out=ROOT/'round2';out.mkdir(exist_ok=True)
rows=[json.loads(line) for line in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[row for row in rows if row['split']=='val']
assert len(rows)==7230
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
opts.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(ROOT/'train_reid_v2/reid_v1.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
iname=session.get_inputs()[0].name
mean=np.array([.485,.456,.406],np.float32)[None,:,None,None];std=np.array([.229,.224,.225],np.float32)[None,:,None,None]
cv2.setNumThreads(1);start=time.monotonic();features=[]
for offset in range(0,len(rows),96):
    images=[]
    for row in rows[offset:offset+96]:
        image=cv2.imread(str(data/row['file']));assert image is not None
        images.append(image[:,:,::-1].transpose(2,0,1)/np.float32(255))
    batch=(np.asarray(images,dtype=np.float32)-mean)/std
    features.append(session.run(None,{iname:np.ascontiguousarray(batch)})[0])
features=np.concatenate(features)
groups=defaultdict(list)
for i,row in enumerate(rows):groups[(row['video_id'],row['track_id'],row['frame_id']//50)].append(i)
by_video=defaultdict(list)
for (vid,identity,_),inds in groups.items():
    if len(inds)<2:continue
    vec=features[inds].mean(0);vec/=max(np.linalg.norm(vec),1e-9)
    by_video[vid].append((identity,min(rows[i]['frame_id'] for i in inds),max(rows[i]['frame_id'] for i in inds),vec))
positive=[];negative=[]
for clips in by_video.values():
    matrix=np.stack([x[3] for x in clips]);similarity=matrix@matrix.T
    for i,a in enumerate(clips):
        for j,b in enumerate(clips):
            if a[2]>=b[1] or b[1]-a[2]>300:continue
            (positive if a[0]==b[0] else negative).append(float(similarity[i,j]))
assert positive and negative
result={'source':'6 held-out official training games only; public unused','window_frames':50,'minimum_samples':2,'maximum_gap':300,
        'positive_pairs':len(positive),'negative_pairs':len(negative),'calibration':{},'seconds':time.monotonic()-start}
for rate in [.01,.001]:
    threshold=float(np.quantile(negative,1-rate))
    result['calibration'][str(rate)]={'threshold':threshold,'positive_accept':float(np.mean(np.asarray(positive)>=threshold))}
(out/'tracklet_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('TRACKLET_HELD_OUT_CALIBRATION',json.dumps(result),flush=True)
