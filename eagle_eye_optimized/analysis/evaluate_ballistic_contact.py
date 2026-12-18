"""Score frozen source-calibrated motion gates on captured public trajectories.

This is an offline event comparison; it makes no inference speed claim.
"""
from pathlib import Path
import json,sys,importlib.util,types,io,contextlib
import numpy as np
root=Path(__file__).resolve().parents[2]/'codex_analysis'
repo=root.parent/'ChinaMobile_pingpong'
sys.path.insert(0,str(repo/'tools'))
import pp_eval
package=types.ModuleType('contact_test');package.__path__=[str(repo/'participant/pingpang/participant')]
sys.modules['contact_test']=package
spec=importlib.util.spec_from_file_location('contact_test.motion',repo/'analysis/ballistic_contact_events.py')
motion=importlib.util.module_from_spec(spec);spec.loader.exec_module(motion)
cal=json.loads((root/'precision_plan/round6/contact_motion_calibration.json').read_text(encoding='utf-8'))
captures=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'precision_plan/round6/capture').glob('trajectory_*.json'))]
margin=json.loads((repo/'participant/pingpang/participant/configs/table.json').read_text())['normalized_edge_margin']
out=root/'precision_plan/round7';out.mkdir(exist_ok=True);results={}
ballistic=json.loads((out/'ballistic_calibration.json').read_text(encoding='utf-8'))
for name,n,strict in [('rescue4',4,False),('rescue5',5,False),('strict4',4,True),('strict5',5,True),('axis_rescue4',4,False),('axis_noise',4,False)]:
    rows=[]
    for data in captures:
        scale=data['width']/1920
        params={'minimum_side_speed':cal['minimum_side_speed_1920']*scale,
                'max_motion_ratio':cal['noise_aware_quantiles']['0.95'],
                'motion_noise':cal['ball_radius_1920']*scale,
                'flight_points':n,'flight_residual':ballistic['quadratic_residuals'][str(n)]['quantiles']['0.95']*scale,
                'require_long_flight':strict,'vertical_impulse_gate':name.startswith('axis_')}
        if name=='axis_noise':params['flight_residual']=-1.
        events=motion.detect_events(data['trajectory'],params)
        valid=[item for item in data['table_boxes'] if item[1] is not None]
        for f,x,y in events:
            if valid:
                _,box,w,h=min(valid,key=lambda item:abs(item[0]-f))
                mx,my=50.+margin*w,50.+margin*h
                if not (box[0]-mx<=x<=box[2]+mx and box[1]-my<=y<=box[3]+my):continue
            rows.append({'video_id':data['video_id'],'frame_id':f,'x':x,'y':y})
    target=out/f'{name}_offline_predictions.jsonl'
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        assert pp_eval.main(['--manifest',str(root/'snapshot_20261009/pp_manifest.json'),'--gt',str(root/'snapshot_20261009/pp_gt.jsonl'),'--pred',str(target),'--json'])==0
    score=json.loads(output.getvalue())
    results[name]={'parameters':'source-validation 95% quadratic residual; frozen flight length and method',
                   'score':score,'predicted_rows':len(rows),'measurement':'offline only; no FPS estimate'}
    print(name,json.dumps({'effect_score_75':score['effect_score_75'],'overall':score['overall'],'per_angle':score['per_angle']}))
(out/'ballistic_offline.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
