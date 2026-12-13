"""Read-only error attribution. GT-based what-if results are diagnostics, never inference."""
from pathlib import Path
from collections import defaultdict,Counter
import json,sys,math
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'tools'))
import bb_eval as bb
import pp_eval as pp

def rows(path):return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
def grouped(data,key):
    result=defaultdict(list)
    for d in data:result[key(d)].append(d)
    return result

gt=rows(root/'snapshot_20261009/bb_gt.jsonl')
pred=rows(root/'basketball_verified/active_gpu/predictions.jsonl')
vids=bb.load_manifest(root/'snapshot_20261009/bb_manifest.json')
gf=grouped(gt,lambda x:(x['video_id'],x['frame_id']));pf=grouped(pred,lambda x:(x['video_id'],x['frame_id']))
matches={};identities=defaultdict(Counter);identity_sequence=defaultdict(list)
frame_errors=[]
for key in sorted(set(gf)|set(pf)):
    gl,pl=gf[key],pf[key]
    pairs=bb._match_frame([p['bbox'] for p in pl],[g['bbox'] for g in gl]) if gl and pl else []
    for pi,gi in pairs:
        p,g=pl[pi],gl[gi]
        matches[(key[0],key[1],p['track_id'])]=g['track_id']
        identities[(key[0],g['track_id'])][p['track_id']]+=1
        identity_sequence[(key[0],g['track_id'])].append((key[1],p['track_id']))
    frame_errors.append({'video_id':key[0],'frame_id':key[1],'gt':len(gl),'pred':len(pl),
                         'tp':len(pairs),'fn':len(gl)-len(pairs),'fp':len(pl)-len(pairs),
                         'non_game':not bool(gl)})

gate=[p for p in pred if gf[(p['video_id'],p['frame_id'])]]
def oracle_ids(data):
    return [{**p,'track_id':matches.get((p['video_id'],p['frame_id'],p['track_id']),100000+p['track_id'])} for p in data]
scenarios={}
for name,data in [('current',pred),('perfect_non_game_gate',gate),('perfect_identity',oracle_ids(pred)),
                  ('perfect_gate_and_identity',oracle_ids(gate)),('all_GT_as_prediction',gt)]:
    scenarios[name]={k:bb.eval_dataset(data,gt,vids,strict) for k,strict in [('default',False),('strict',True)]}

fragmentation=[]
for key,counts in identities.items():
    seq=sorted(identity_sequence[key]);switches=[{'frame_id':b[0],'from':a[1],'to':b[1],'gap':b[0]-a[0]} for a,b in zip(seq,seq[1:]) if a[1]!=b[1]]
    fragmentation.append({'video_id':key[0],'gt_id':key[1],'matched_frames':sum(counts.values()),
                          'pred_id_count':len(counts),'largest_fragment':max(counts.values()),
                          'top_ids':counts.most_common(5),'switches':switches})
fragmentation.sort(key=lambda d:d['matched_frames']-d['largest_fragment'],reverse=True)
bb_report={'scenarios':scenarios,'identity_fragmentation':fragmentation,'frame_errors':frame_errors,
           'unique_GT_tracks':len({(g['video_id'],g['track_id']) for g in gt}),
           'unique_pred_tracks':len({(p['video_id'],p['track_id']) for p in pred}),
           'non_game_prediction_boxes':sum(e['pred'] for e in frame_errors if e['non_game']),
           'game_frame_unmatched_boxes':sum(e['fp'] for e in frame_errors if not e['non_game'])}

gt=rows(root/'snapshot_20261009/pp_gt.jsonl')
pred=rows(root/'gpu_verified/buffered_active_gpu/predictions.jsonl')
gtv=grouped(gt,lambda g:g['video_id']);pv=grouped(pred,lambda p:p['video_id'])
traj=json.loads((root/'snapshot_20261009/traj_cache_ref.json').read_text(encoding='utf-8'))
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
out=root/'precision_plan';out.mkdir(exist_ok=True)
(out/'basketball_error_audit.json').write_text(json.dumps(bb_report,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'pingpang_error_audit.json').write_text(json.dumps(pp_report,ensure_ascii=False,indent=2),encoding='utf-8')
print('BASKETBALL',json.dumps({k:bb_report[k] for k in ['unique_GT_tracks','unique_pred_tracks','non_game_prediction_boxes','game_frame_unmatched_boxes']},ensure_ascii=False))
for name,v in scenarios.items():print('DIAGNOSTIC_ONLY',name,{k:{n:d[n] for n in ['idf1','mota','effect_score_75']} for k,d in v.items()})
print('PINGPANG',{'missed':len(misses),'false_positive':len(false),'misses_with_track':pp_report['misses_with_track_available'],
                 'near_GT_false_positive':pp_report['false_positives_within_4_frames_of_GT'],
                 'matched_frame_errors':dict(Counter(d['frame_error'] for d in matched_all))})
