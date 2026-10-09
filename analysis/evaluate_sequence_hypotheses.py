"""Offline diagnostic comparison; measured complete runs are required for adoption."""
from pathlib import Path
from collections import defaultdict
import json,sys,time
import numpy as np
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/tools')
from round2_bb_capture.sequence_tracker import track_sequence
import bb_eval as scoring
root=Path('/participant/codex_bb');out=root/'round2';out.mkdir(exist_ok=True)
capture=Path((root/'latest_round2_capture.txt').read_text(encoding='utf-8').strip())
data=[dict(np.load(p,allow_pickle=False)) for p in sorted(capture.glob('visual_capture_*.npz'))]
held=json.loads((out/'tracklet_calibration.json').read_text(encoding='utf-8'))
scene=json.loads((out/'scene_calibration.json').read_text(encoding='utf-8'))
strict=held['calibration']['0.001']['threshold'];loose=held['calibration']['0.01']['threshold']
safe=scene['calibration']['1.0']['threshold'];balanced=scene['calibration']['0.995']['threshold']
choices={
 'reference':{},
 'geometry_looser':{'iou_threshold':.25},
 'two_stage':{'high_threshold':.5},
 'geometry_rescue':{'rescue':True},
 'stitch_strict':{'appearance_threshold':strict},
 'stitch_balanced':{'appearance_threshold':loose},
 'scene_safe':{'scene_threshold':safe,'scene_mode':'median'},
 'scene_balanced':{'scene_threshold':balanced,'scene_mode':'median'},
 'scene_safe_stitch':{'scene_threshold':safe,'scene_mode':'median','appearance_threshold':strict},
 'scene_balanced_stitch':{'scene_threshold':balanced,'scene_mode':'median','appearance_threshold':strict},
 'joint_conservative':{'scene_threshold':safe,'scene_mode':'median','appearance_threshold':strict,'rescue':True},
 'joint_balanced':{'scene_threshold':balanced,'scene_mode':'median','appearance_threshold':loose,'rescue':True},
 'joint_two_stage':{'scene_threshold':balanced,'scene_mode':'median','appearance_threshold':loose,'high_threshold':.5},
}
inp=Path('/participant/basketball/public_data');manifest=scoring.load_manifest(inp/'manifest.json');gt=scoring.load_jsonl(inp/'gt_public.jsonl')
truth=defaultdict(int)
for row in gt:truth[(row['video_id'],row['frame_id'])]+=1
reports={}
for name,options in choices.items():
    start=time.monotonic();pred=[];diagnostics=[]
    for video in data:
        rows,info=track_sequence(video['frames'],video['dets'],video['embeddings'],video['non_game_probability'],options)
        vid=str(video['video_id']);pred.extend({'video_id':vid,**row} for row in rows)
        info['video_id']=vid;diagnostics.append(info)
    metrics=scoring.eval_dataset(pred,gt,manifest,True)
    folder=out/name;folder.mkdir(exist_ok=True)
    (folder/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pred),encoding='utf-8')
    report={'options':options,'strict':metrics,'diagnostics':diagnostics,'diagnostic_processing_seconds':time.monotonic()-start,
            'note':'CPU hypothesis comparison on captured visual features, not a measured formal speed result'}
    (folder/'score.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');reports[name]=report
    print('SEQUENCE_HYPOTHESIS',name,{key:metrics[key] for key in ['idf1','mota','fp','fn','idsw','effect_score_75']},'links',sum(len(x['links']) for x in diagnostics),flush=True)
assert abs(reports['reference']['strict']['effect_score_75']-45.986)<.001,'Captured detector replay does not match baseline'
# Quantify classifier errors by existing annotation segments, for diagnosis only.
segments=[]
for video in data:
    vid=str(video['video_id']);prob=video['non_game_probability'];valid=np.array([truth[(vid,f)]>0 for f in range(len(prob))])
    boundaries=np.r_[0,np.flatnonzero(valid[1:]!=valid[:-1])+1,len(valid)]
    for a,b in zip(boundaries,boundaries[1:]):
        segments.append({'video_id':vid,'start':int(a),'end_exclusive':int(b),'game':bool(valid[a]),
            'median_non_game_probability':float(np.median(prob[a:b])),'min':float(prob[a:b].min()),'max':float(prob[a:b].max())})
(out/'scene_segment_audit.json').write_text(json.dumps(segments,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'hypotheses.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
print('SCENE_SEGMENT_AUDIT',json.dumps(segments,ensure_ascii=False),flush=True)
