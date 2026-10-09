"""Calibrate local quadratic flight residuals on official source validation only."""
from pathlib import Path
import json,numpy as np
root=Path('/participant/codex_pp');raw=Path('/root/pp_train_data')
plan=json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'))
residuals={4:[],5:[]};radii=[]
for video in plan['videos']:
    if video['split']!='val':continue
    ann=json.loads((raw/video['annotation_path'].removeprefix('pp_train_data/')).read_text(encoding='utf-8'))
    scale=1920/video['width'];points={}
    for frame in ann['frames']:
        boxes=[b for item in frame['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']]
        if len(boxes)!=1:continue
        x1,y1,x2,y2=boxes[0];points[frame['frame_id']]=np.array([(x1+x2)/2,(y1+y2)/2])*scale
        radii.append(max(x2-x1,y2-y1)*scale/2)
    for count in residuals:
        t=np.arange(count,dtype=float);a=np.stack([np.ones(count),t,t*t],axis=1)
        project=a@np.linalg.pinv(a)
        for f in sorted(points):
            if not all(f+j in points for j in range(count)):continue
            xy=np.stack([points[f+j] for j in range(count)])
            residuals[count].append(float(np.linalg.norm(xy-project@xy,axis=1).max()))
report={'source':'28 source-disjoint official training validation clips; public unused',
        'ball_radius_1920':float(np.median(radii)),
        'quadratic_residuals':{str(n):{'windows':len(v),'quantiles':{str(q):float(np.quantile(v,q)) for q in [.95,.99]}} for n,v in residuals.items()},
        'method':'local quadratic two-dimensional flight fit; no supervised contact labels'}
out=root/'round7';out.mkdir(exist_ok=True)
(out/'ballistic_calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('BALLISTIC_SOURCE_CALIBRATION',json.dumps(report),flush=True)
