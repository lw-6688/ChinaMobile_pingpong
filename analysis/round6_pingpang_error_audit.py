"""Read-only error attribution. GT-based what-if results are diagnostics, never inference."""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys,math
import numpy as np
root=Path(__file__).resolve().parent.parent.parent/'codex_analysis'
sys.path.insert(0,str(root.parent/'ChinaMobile_pingpong/tools'))
import bb_eval as bb
import pp_eval as pp

def rows(path):return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
def grouped(data,key):
    result=defaultdict(list)
    for d in data:result[key(d)].append(d)
    return result

gt=rows(root/'snapshot_20261009/pp_gt.jsonl')
pred=rows(root/'precision_plan/round5/evaluations/pingpang/formal/predictions.jsonl')
gtv=grouped(gt,lambda g:g['video_id']);pv=grouped(pred,lambda p:p['video_id'])
traj={}
for p in (root/'precision_plan/round6/capture').glob('trajectory_*.json'):
 r=json.loads(p.read_text(encoding='utf-8'));traj[r['video_id']]=r['trajectory']
videos=pp.load_manifest(root/'snapshot_20261009/pp_manifest.json')
misses=[];false=[];matched_all=[]
for vid,meta in videos.items():
    gl=[g for g in gtv[vid] if g.get('valid',True)];il=[g for g in gtv[vid] if not g.get('valid',True)];pl=pv[vid]
    points=lambda data:[(d['frame_id'],d['x'],d['y']) for d in data]
    pairs=pp._match(points(pl),points(gl));usedp={a for a,b in pairs};usedg={b for a,b in pairs}
    remaining=[i for i in range(len(pl)) if i not in usedp]
    ignored={remaining[a] for a,b in pp._match(points([pl[i] for i in remaining]),points(il))}
    for pi,gi in pairs:
        p,g=pl[pi],gl[gi];matched_all.append({'video_id':vid,'angle':str(meta['angle']),'frame_error':p['frame_id']-g['frame_id'],
                                            'distance':math.hypot(p['x']-g['x'],p['y']-g['y'])})
    for i,g in enumerate(gl):
        if i in usedg:continue
        near=[t for t in traj[vid] if abs(t[0]-g['frame_id'])<=1]
        track_hit=any(math.hypot(t[1]-g['x'],t[2]-g['y'])<=50 for t in near)
        misses.append({**g,'angle':str(meta['angle']),'track_point_available':track_hit,
                       'window':[t for t in traj[vid] if abs(t[0]-g['frame_id'])<=6],
                       'nearest_predictions':sorted(pl,key=lambda p:abs(p['frame_id']-g['frame_id']))[:2]})
    for i,p in enumerate(pl):
        if i in usedp or i in ignored:continue
        nearest=min(gl,key=lambda g:abs(g['frame_id']-p['frame_id']))
        false.append({**p,'angle':str(meta['angle']),'nearest_gt':nearest,
                      'frame_error':p['frame_id']-nearest['frame_id'],
                      'distance':math.hypot(p['x']-nearest['x'],p['y']-nearest['y']),
                      'window':[t for t in traj[vid] if abs(t[0]-p['frame_id'])<=6]})
pp_report={'misses':misses,'false_positives':false,'matched_events':matched_all,
           'misses_with_track_available':sum(d['track_point_available'] for d in misses),
           'false_positives_within_4_frames_of_GT':sum(abs(d['frame_error'])<=4 for d in false)}

out=root/'precision_plan/round6';out.mkdir(exist_ok=True)
(out/'pingpang_error_audit.json').write_text(json.dumps(pp_report,ensure_ascii=False,indent=2),encoding='utf-8')
print('PINGPANG',{'missed':len(misses),'false_positive':len(false),'misses_with_track':pp_report['misses_with_track_available'],'near_GT_false_positive':pp_report['false_positives_within_4_frames_of_GT'],'matched_frame_errors':dict(Counter(d['frame_error'] for d in matched_all))})
for r in misses:print('MISSED_CONTACT',r['video_id'],r['frame_id'],r['track_point_available'],r['window'])
for r in false:
 print('FALSE_CONTACT',r['video_id'],r['frame_id'],'nearest_offset',r['frame_error'],'points',r['window'])
