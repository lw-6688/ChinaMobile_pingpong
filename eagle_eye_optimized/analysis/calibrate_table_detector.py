"""Validate table boxes and derive edge padding from disjoint training sources, on CPU."""
from pathlib import Path
import json,cv2,numpy as np,time
from codex_pp_table.table_locator import TableLocator
root=Path('/participant/codex_pp');data=root/'table_detector_data';trained=root/'train_table_detector_v1'
cv2.setNumThreads(2);locator=TableLocator(trained/'table.onnx')
rows=[json.loads(x) for x in (data/'samples.jsonl').read_text(encoding='utf-8').splitlines() if json.loads(x)['split']=='val']
ious=[];errors=[];missing=0;start=time.monotonic()
for row in rows:
    image=Path(row['file']).name;frame=cv2.imread(str(data/'images/val'/image));assert frame is not None
    h,w=frame.shape[:2];box=locator.locate(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    if box is None:missing+=1;continue
    box=box/np.array([w,h,w,h]);gt=np.array(row['box'])
    inter=np.maximum(np.minimum(box[2:],gt[2:])-np.maximum(box[:2],gt[:2]),0).prod()
    union=np.prod(box[2:]-box[:2])+np.prod(gt[2:]-gt[:2])-inter;ious.append(float(inter/max(union,1e-9)))
    errors.append(float(max(0,box[0]-gt[0],box[1]-gt[1],gt[2]-box[2],gt[3]-box[3])))
assert ious
result={'source':'held-out official pingpong training source groups only','frames':len(rows),'missing_tables':missing,
        'mean_iou':float(np.mean(ious)),'median_iou':float(np.median(ious)),
        'normalized_edge_margin':float(np.quantile(errors,.99)),'seconds':time.monotonic()-start,'gpu_used':False}
(trained/'validation.json').write_text(json.dumps(result,indent=2));print('TABLE_DETECTOR_INDEPENDENT_VALIDATION',json.dumps(result),flush=True)
# Poor localization is blocked before running the contact filter.
assert result['mean_iou']>=.75 and missing<len(rows)*.1,'Table model validation insufficient; keep baseline'
from shutil import copy2
dst=Path('/participant/codex_pp_table');copy2(trained/'table.onnx',dst/'weights/table.onnx')
(dst/'configs/table.json').write_text(json.dumps({'normalized_edge_margin':result['normalized_edge_margin'],
    'source':'99th percentile edge error on held-out training sources; at least 50 pixel padding at inference'},indent=2))
print('TABLE_CANDIDATE_WEIGHTS_AND_CONFIG_READY')
