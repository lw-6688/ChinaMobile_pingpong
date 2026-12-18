"""Calibrate trajectory smoothness using only held-out official training clips."""
from pathlib import Path
import json
import numpy as np

root = Path('/participant/codex_pp')
raw = Path('/root/pp_train_data')
plan = json.loads((root/'pingpang_training_split.json').read_text(encoding='utf-8'))
ratios, radii, triples, velocities = [], [], 0, []
for video in plan['videos']:
    if video['split'] != 'val':
        continue
    annotation = json.loads((raw/video['annotation_path'].removeprefix('pp_train_data/')).read_text(encoding='utf-8'))
    points = {}
    scale = 1920 / video['width']
    for frame in annotation['frames']:
        boxes = [b for item in frame['annotations'] if item['label']=='ball' for b in item['bbox_xyxy']]
        if len(boxes) != 1:
            continue
        x1,y1,x2,y2 = boxes[0]
        points[frame['frame_id']] = np.array([(x1+x2)/2,(y1+y2)/2])*scale
        radii.append(max(x2-x1,y2-y1)*scale/2)
    for f in sorted(points):
        if f-1 not in points or f+1 not in points:
            continue
        a,b = points[f]-points[f-1], points[f+1]-points[f]
        # Ratio is independent of image scale and rejects a single jump
        # joining otherwise stationary points. Ball-radius allowance covers noise.
        ratio = float(np.linalg.norm(b-a)/(np.linalg.norm(a)+np.linalg.norm(b)+1e-9))
        ratios.append(ratio)
        velocities.append((a,b))
        triples += 1
radius = float(np.median(radii))
noise_ratios = [float(np.linalg.norm(b-a)/(np.linalg.norm(a)+np.linalg.norm(b)+2*radius)) for a,b in velocities]
report = {'source':'28 source-disjoint official training validation clips; annotations only; public unused',
          'triples':triples, 'ball_radius_1920':radius,
          'smoothness_quantiles':{str(q):float(np.quantile(ratios,q)) for q in [.90,.95,.98,.99,.995]},
          'noise_aware_quantiles':{str(q):float(np.quantile(noise_ratios,q)) for q in [.90,.95,.98,.99,.995]},
          'minimum_side_speed_1920':radius/2,
          'calibration_kind':'motion geometry, not contact labels or contest score'}
out=root/'round6';out.mkdir(exist_ok=True)
(out/'contact_motion_calibration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('CONTACT_MOTION_SOURCE_CALIBRATION',json.dumps(report),flush=True)
