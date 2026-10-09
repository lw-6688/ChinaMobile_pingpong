"""Choose association weight with source-disjoint official training identities."""
from pathlib import Path
from collections import defaultdict,Counter
import json,time,sys,cv2,numpy as np,onnxruntime as ort
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,'/participant')
from round3_bb_capture.online_appearance_tracker import OnlineAppearanceTracker
root=Path('/participant/codex_bb');data=root/'reid_crops';out=root/'round3'
rows=[json.loads(x) for x in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows=[r for r in rows if r['split']=='val'];assert len(rows)==7230
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
opts.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(root/'train_reid_v2/reid_v1.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
name=session.get_inputs()[0].name;mean=np.array([.485,.456,.406],np.float32)[None,:,None,None];std=np.array([.229,.224,.225],np.float32)[None,:,None,None]
cv2.setNumThreads(1);features=[];start=time.monotonic()
for offset in range(0,len(rows),96):
 images=[cv2.imread(str(data/r['file']))[:,:,::-1].transpose(2,0,1)/np.float32(255) for r in rows[offset:offset+96]]
 features.append(session.run(None,{name:np.ascontiguousarray((np.asarray(images)-mean)/std)})[0])
features=np.concatenate(features);videos=defaultdict(lambda:defaultdict(list))
for i,row in enumerate(rows):videos[row['video_id']][row['frame_id']].append(i)
reports={}
for weight in [0.,.25,.5,.75]:
 total=correct=0;identity_switch=0
 for vid,frames in videos.items():
  tracker=OnlineAppearanceTracker(appearance_weight=weight,rescue=True,high_th=.1,low_th=.1,max_age=2,min_hits=1)
  pairs=Counter();count=0;previous={}
  for fid,inds in sorted(frames.items()):
   boxes=np.array([rows[i]['bbox']+[1.] for i in inds],np.float32)
   tracks=tracker.update(boxes,features[inds])
   for tid,box in tracks:
    k=int(np.argmax(np.array([np.linalg.norm(box-np.array(rows[i]['bbox'])) for i in inds])*-1))
    assert np.max(np.abs(box-np.array(rows[inds[k]]['bbox'])))<1e-3
    truth=rows[inds[k]]['track_id'];pairs[(tid,truth)]+=1;count+=1
    if truth in previous and previous[truth]!=tid:identity_switch+=1
    previous[truth]=tid
  pids=sorted({k[0] for k in pairs});gids=sorted({k[1] for k in pairs})
  contingency=np.array([[pairs[(a,b)] for b in gids] for a in pids])
  a,b=linear_sum_assignment(-contingency);correct+=int(contingency[a,b].sum());total+=count
 reports[str(weight)]={'identity_accuracy':correct/max(total,1),'idtp':correct,'rows':total,'identity_switches':identity_switch}
best=max(reports,key=lambda k:(reports[k]['identity_accuracy'],-reports[k]['identity_switches'],-float(k)))
record={'source':'6 held-out official training games; public unused','samples':len(rows),'sample_step':15,
 'note':'Clean annotated boxes, sparse 15-frame sampling; not a measured detector tracking score',
 'weights':reports,'selected_weight':float(best),'pair_threshold':.5186741948127747,'seconds':time.monotonic()-start}
(out/'online_association_calibration.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print('ONLINE_IDENTITY_HELD_OUT_CALIBRATION',json.dumps(record),flush=True)
