"""Choose scene thresholds on disjoint official training games only."""
from pathlib import Path
import cv2,json,numpy as np,onnxruntime as ort
root=Path('/participant/codex_bb');data=Path('/participant/tools/bb/clf_data')
split=json.loads((root/'train_scene_v3/training_split.json').read_text(encoding='utf-8'))
video_split={v['video_id']:v['split'] for v in split['videos']}
rows=[r for r in json.loads((data/'labels.json').read_text(encoding='utf-8')) if video_split[r['video_id']]=='val']
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
options.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(root/'train_scene_v3/scene_v3.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
name=session.get_inputs()[0].name;mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
prob=[];labels=[];cv2.setNumThreads(1)
for row in rows:
    image=cv2.imread(str(data/'frames'/row['file']));assert image is not None
    image=cv2.resize(image,(224,126))[:,:,::-1].astype(np.float32)/255
    image=np.ascontiguousarray(((image-mean)/std).transpose(2,0,1)[None])
    prob.append(float(session.run(None,{name:image})[0][0,0]));labels.append(row['label'])
prob=np.array(prob);labels=np.array(labels)
result={'source':'6 held-out official training games only; public unused','frames':len(rows),'calibration':{}}
for recall in [.995,1.]:
    threshold=float(np.quantile(prob[labels==1],recall))
    result['calibration'][str(recall)]={'threshold':threshold,'game_recall':float(np.mean(prob[labels==1]<=threshold)),
        'non_game_recall':float(np.mean(prob[labels==0]>threshold))}
(root/'round2/scene_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print('SCENE_HELD_OUT_CALIBRATION',json.dumps(result),flush=True)
