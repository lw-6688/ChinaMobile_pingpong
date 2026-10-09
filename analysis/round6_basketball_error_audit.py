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

gt=rows(root/'snapshot_20261009/bb_gt.jsonl')
pred=rows(root/'precision_plan/round5/evaluations/basketball/formal/predictions.jsonl')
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


out=root/'precision_plan/round6';out.mkdir(exist_ok=True)
(out/'basketball_error_audit.json').write_text(json.dumps(bb_report,ensure_ascii=False,indent=2),encoding='utf-8')
for name,v in scenarios.items():print('DIAGNOSTIC_ONLY',name,{k:{n:d[n] for n in ['idf1','mota','effect_score_75']} for k,d in v.items()})
print('ERROR_BREAKDOWN',bb_report['non_game_prediction_boxes'],bb_report['game_frame_unmatched_boxes'])
print('LARGEST_FRAGMENT_LOSSES',json.dumps(fragmentation[:4],ensure_ascii=False))
