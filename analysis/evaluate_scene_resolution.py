"""Evaluate higher resolution scene probabilities, separate from model training."""
from pathlib import Path
import json,time,sys
import cv2,numpy as np,onnxruntime as ort
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/tools')
from round2_bb_capture.sequence_tracker import track_sequence
import bb_eval as scoring
root=Path('/participant/codex_bb');trained=root/'round2/scene_resolution';data=root/'detector_data'
options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
options.add_session_config_entry('session.intra_op.allow_spinning','0')
session=ort.InferenceSession(str(trained/'scene.onnx'),sess_options=options,providers=['CPUExecutionProvider']);iname=session.get_inputs()[0].name
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32);cv2.setNumThreads(1)
def probability(bgr):
    image=cv2.resize(bgr,(384,216))[:,:,::-1].astype(np.float32)/255
    x=np.ascontiguousarray(((image-mean)/std).transpose(2,0,1)[None])
    return float(session.run(None,{iname:x})[0][0,0])
rows=[json.loads(x) for x in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines()]
values=[];labels=[]
for row in rows:
    if row['split']!='val':continue
    image=cv2.imread(str(data/row['file']));assert image is not None
    values.append(probability(image));labels.append(bool(row['players']))
values=np.array(values);labels=np.array(labels);calibration={}
for recall in [.995,1.]:
    threshold=float(np.quantile(values[labels],recall))
    calibration[str(recall)]={'threshold':threshold,'game_recall':float(np.mean(values[labels]<=threshold)),
        'non_game_recall':float(np.mean(values[~labels]>threshold))}
(trained/'calibration.json').write_text(json.dumps({'source':'held-out official training games only','calibration':calibration},indent=2),encoding='utf-8')
public=Path('/participant/basketball/public_data');manifest=scoring.load_manifest(public/'manifest.json');gt=scoring.load_jsonl(public/'gt_public.jsonl')
capture=Path((root/'latest_round2_capture.txt').read_text(encoding='utf-8').strip());videos=[]
for i,meta in enumerate(manifest.values()):
    visual=dict(np.load(capture/f'visual_capture_{i:02d}.npz',allow_pickle=False));prob=[]
    video=cv2.VideoCapture(str(public/meta['path']));assert video.isOpened()
    try:
        while True:
            ok,image=video.read()
            if not ok:break
            prob.append(probability(image))
    finally:video.release()
    assert len(prob)==750
    visual['non_game_probability']=np.array(prob);videos.append(visual)
    np.save(trained/f'public_probability_{i:02d}.npy',np.array(prob))
cal=json.loads((root/'round2/tracklet_calibration.json').read_text(encoding='utf-8'))
for name,key in [('higher_resolution_safe','1.0'),('higher_resolution_balanced','0.995')]:
    config={'scene_threshold':calibration[key]['threshold'],'scene_mode':'median','rescue':True,
            'appearance_threshold':cal['calibration']['0.01']['threshold']}
    pred=[];diagnostics=[];start=time.monotonic()
    for visual in videos:
        rows,info=track_sequence(visual['frames'],visual['dets'],visual['embeddings'],visual['non_game_probability'],config)
        vid=str(visual['video_id']);pred.extend({'video_id':vid,**row} for row in rows);diagnostics.append(info)
    result={'options':config,'strict':scoring.eval_dataset(pred,gt,manifest,True),'diagnostics':diagnostics,'diagnostic_processing_seconds':time.monotonic()-start}
    folder=root/'round2'/name;folder.mkdir(exist_ok=True)
    (folder/'score.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pred),encoding='utf-8')
    print('HIGHER_RESOLUTION_HYPOTHESIS',name,result['strict'],flush=True)
