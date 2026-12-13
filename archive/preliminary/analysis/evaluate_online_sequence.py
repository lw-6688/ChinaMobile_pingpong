"""Diagnose the independently calibrated online appearance method on visual capture."""
from pathlib import Path
import sys,json,numpy as np,argparse
sys.path.insert(0,'/participant');sys.path.insert(0,'/participant/tools')
from round3_bb_online.sequence_tracker import track_sequence
import bb_eval as b
root=Path('/participant/codex_bb');out=root/'round3';capture=Path((root/'latest_round3_capture.txt').read_text(encoding='utf-8').strip())
ap=argparse.ArgumentParser();ap.add_argument('--stride',type=int,default=1);ap.add_argument('--scene-flip',action='store_true');args=ap.parse_args()
options=json.loads(Path('/participant/round3_bb_online/configs/sequence.json').read_text(encoding='utf-8'))
if args.scene_flip:
 options['scene_threshold']=json.loads((out/'scene_flip_calibration.json').read_text(encoding='utf-8'))['threshold']
 options['scene_ensemble']='horizontal_flip_mean'
prediction=[];diagnostics=[]
for index,p in enumerate(sorted(capture.glob('visual_capture_*.npz'))):
 d=dict(np.load(p,allow_pickle=False));d['embeddings'][d['frames']%args.stride!=0]=0
 if args.scene_flip:d['non_game_probability']=np.load(out/f'scene_flip_probability_{index:02d}.npy',allow_pickle=False)
 rows,info=track_sequence(d['frames'],d['dets'],d['embeddings'],d['non_game_probability'],options)
 vid=str(d['video_id']);prediction.extend({'video_id':vid,**row} for row in rows);diagnostics.append({'video_id':vid,**info})
inp=Path('/participant/basketball/public_data')
score=b.eval_dataset(prediction,b.load_jsonl(inp/'gt_public.jsonl'),b.load_manifest(inp/'manifest.json'),True)
report={'options':options,'strict':score,'diagnostics':diagnostics,'note':'CPU visual replay; no formal FPS claim'}
report['embedding_stride']=args.stride
tag=f'online_stride{args.stride}'+('_scene_flip' if args.scene_flip else '')
(out/f'{tag}_predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in prediction),encoding='utf-8')
(out/f'{tag}_diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('CALIBRATED_ONLINE_PUBLIC_DIAGNOSTIC',json.dumps(report,ensure_ascii=False),flush=True)
