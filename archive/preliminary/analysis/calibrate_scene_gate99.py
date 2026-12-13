"""Calibrate reflected-image scene averaging on independent training games."""
from pathlib import Path
import json,time,sys,cv2,numpy as np,onnxruntime as ort
root=Path('/participant/codex_bb');out=root/'round5';data=Path('/participant/tools/bb/clf_data')
split=json.loads((root/'train_scene_v3/training_split.json').read_text(encoding='utf-8'))
mapping={r['video_id']:r['split'] for r in split['videos']}
rows=[r for r in json.loads((data/'labels.json').read_text(encoding='utf-8')) if mapping[r['video_id']]=='val']
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
opts.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(root/'train_scene_v3/scene_v3.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
name=session.get_inputs()[0].name;mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
cv2.setNumThreads(1)
def infer(image):
 rgb=cv2.resize(image,(224,126))[:,:,::-1].astype(np.float32)/255.
 x=np.ascontiguousarray(((rgb-mean)/std).transpose(2,0,1)[None])
 a=float(session.run(None,{name:x})[0][0,0]);b=float(session.run(None,{name:np.ascontiguousarray(x[...,::-1])})[0][0,0])
 return (a+b)/2
prob=[];labels=[];start=time.monotonic()
for r in rows:
 image=cv2.imread(str(data/'frames'/r['file']));assert image is not None
 prob.append(infer(image));labels.append(r['label'])
prob=np.array(prob);labels=np.array(labels);threshold=float(np.quantile(prob[labels==1],.99))
assert abs(float(np.quantile(prob[labels==1],.995))-.0030323621293063927)<1e-8
result={'source':'6 held-out official training games only; public unused','frames':len(rows),'threshold':threshold,'target_game_recall':.99,
 'game_recall':float(np.mean(prob[labels==1]<=threshold)),'non_game_recall':float(np.mean(prob[labels==0]>threshold)),
 'ensemble':'arithmetic mean of original and reflected scene probabilities','seconds':time.monotonic()-start}
(out/'scene_gate99_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('SCENE_FLIP_HELD_OUT_CALIBRATION',json.dumps(result),flush=True)

import shutil
candidate=Path('/participant/round5_bb_gate99');assert not candidate.exists();shutil.copytree('/participant/round5_bb_half2',candidate,ignore=shutil.ignore_patterns('__pycache__'))
p=candidate/'configs/sequence.json';options=json.loads(p.read_text(encoding='utf-8'));options['scene_threshold']=threshold;p.write_text(json.dumps(options,indent=2),encoding='utf-8')
np.savez_compressed(out/'held_out_scene_gate.npz',probability=prob,labels=labels)
