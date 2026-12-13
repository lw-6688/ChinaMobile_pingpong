"""Calibrate conservative appearance reconnection on held-out training games only."""
from pathlib import Path
from collections import defaultdict
import json,cv2,numpy as np,time,onnxruntime as ort,argparse
ap=argparse.ArgumentParser();ap.add_argument('--model',default='train_reid_v1');args=ap.parse_args()
assert args.model in ['train_reid_v1','train_reid_v2']
root=Path('/participant/codex_bb');data=root/'reid_crops';model=root/args.model
cv2.setNumThreads(1)
rows=[json.loads(x) for x in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(x)['split']=='val']
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
opts.add_session_config_entry('session.intra_op.allow_spinning','0')
sess=ort.InferenceSession(str(model/'reid_v1.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
features=[];start=time.monotonic()
for i in range(0,len(rows),96):
    batch=[]
    for row in rows[i:i+96]:
        rgb=cv2.imread(str(data/row['file']))[:,:,::-1].astype(np.float32)/255
        batch.append(((rgb-mean)/std).transpose(2,0,1))
    features.append(sess.run(None,{'images':np.ascontiguousarray(batch,dtype=np.float32)})[0])
e=np.concatenate(features);videos=defaultdict(list)
for i,row in enumerate(rows):videos[row['video_id']].append(i)
positive=[];negative=[];rng=np.random.default_rng(42)
for inds in videos.values():
    ar=np.array(inds);sim=e[ar]@e[ar].T
    times=np.array([rows[i]['frame_id'] for i in inds]);ids=np.array([rows[i]['track_id'] for i in inds])
    allowed=np.abs(times[:,None]-times[None,:])>=25;same=ids[:,None]==ids[None,:]
    for i in range(len(inds)):
        p=np.flatnonzero(allowed[i]&same[i]);n=np.flatnonzero(allowed[i]&~same[i])
        if not len(p) or not len(n):continue
        positive.extend(sim[i,rng.choice(p,min(8,len(p)),replace=False)].tolist())
        negative.extend(sim[i,rng.choice(n,min(16,len(n)),replace=False)].tolist())
calibration={}
for fpr in [.01,.001,.0001]:
    th=float(np.quantile(negative,1-fpr));calibration[str(fpr)]={'threshold':th,'positive_accept':float(np.mean(np.array(positive)>=th))}
result={'source':'6 held-out official training games; public unused','pairs_negative':len(negative),'pairs_positive':len(positive),
        'calibration':calibration,'seconds':time.monotonic()-start,'gpu_used':False}
(model/'conservative_calibration.json').write_text(json.dumps(result,indent=2))
print('REID_CPU_CALIBRATION',json.dumps(result),flush=True)
