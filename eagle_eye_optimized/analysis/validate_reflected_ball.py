"""Compare reflected-image completion on official source-disjoint ball annotations."""
from pathlib import Path
import json,time,sys
import cv2,numpy as np
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/pingpang')
from core.trt import load_or_build
from round2_pp_vote.runtime import BufferedTrtInfer
from round2_pp_gap_fill.ball_vote_detector import VotingBallDetector,fuse

root=Path('/participant/codex_pp');raw=Path('/root/pp_train_data');out=root/'round3';out.mkdir(exist_ok=True)
plan=json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'));model,how=load_or_build('/participant/pingpang/participant/weights/ball.onnx','/participant/out_selftest/pingpang/trt_cache',input_name='input',shape=(1,9,288,512),log=print)
infer=BufferedTrtInfer(model);counts={mode:{'tp':0,'fp':0,'fn':0,'distance_sum':0.} for mode in ['gap_fill','reflected_gap_fill']};cv2.setNumThreads(1);start=time.monotonic()
for video in plan['videos']:
    if video['split']!='val':continue
    annotation=json.loads((raw/video['annotation_path'].removeprefix('pp_train_data/')).read_text(encoding='utf-8'))
    truth={frame['frame_id']:[b for item in frame['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']] for frame in annotation['frames']}
    width,height=video['width'],video['height'];pending={};detector=VotingBallDetector(infer,Path('/participant/pingpang/participant/weights/ball.onnx'),input_buffer=infer.input_array)
    cap=cv2.VideoCapture(str(raw/video['video_path']));assert cap.isOpened();fid=0
    def score(frame,votes):
        if frame not in truth:return
        boxes=truth[frame]
        for mode,value in counts.items():
            selected={k:v for k,v in votes.items() if k<3} if mode=='gap_fill' else votes
            point=fuse(selected,width,height,'gap_fill')
            if point is None:value['fn']+=bool(boxes);continue
            distance=min((np.hypot(point['x']-(b[0]+b[2])/2,point['y']-(b[1]+b[3])/2) for b in boxes),default=float('inf'))
            if distance<=50*width/1920:value['tp']+=1;value['distance_sum']+=float(distance)*1920/width
            else:value['fp']+=1;value['fn']+=bool(boxes)
    while True:
        ok,image=cap.read()
        if not ok:break
        frame=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        detector._buf.append(detector._normalize(frame));detector._buf=detector._buf[-3:]
        np.concatenate(detector._buf,axis=0,out=detector._input_buffer[0]);heat=infer(detector._input_buffer)[0].copy()
        np.copyto(detector._input_buffer,detector._input_buffer[...,::-1].copy())
        reflected=infer(detector._input_buffer)[0][...,::-1].copy()
        for channel in range(3):
            target=fid-2+channel
            if target>=0:
                pending.setdefault(target,{})[channel]=heat[channel].copy()
                pending[target][channel+3]=reflected[channel].copy()
        if fid>=2:score(fid-2,pending.pop(fid-2))
        fid+=1
    cap.release()
    for frame,votes in sorted(pending.items()):score(frame,votes)
    assert fid==video['n_frames'];print('BALLOT_SOURCE_VIDEO_VALIDATED',video['video_id'],flush=True)
for mode,c in counts.items():
    c['precision']=c['tp']/max(c['tp']+c['fp'],1);c['recall']=c['tp']/max(c['tp']+c['fn'],1);c['f1']=2*c['tp']/max(2*c['tp']+c['fp']+c['fn'],1)
    c['mean_error_1080_scale']=c.pop('distance_sum')/max(c['tp'],1)
result={'source':'28 source-disjoint official training clips; public GT unused','metrics':counts,'seconds':time.monotonic()-start,'score_type':'ball-center frame detection, not contact-event contest score'}
(out/'reflected_ball_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print('BALL_VOTE_HELD_OUT_RESULT',json.dumps(result,ensure_ascii=False),flush=True)
