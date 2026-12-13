from pathlib import Path
import json
root=Path(__file__).resolve().parent
plan=json.loads((root/'precision_plan/pingpang_training_split.json').read_text(encoding='utf-8'))
v=plan['videos'][0]
print('TRAINING_TABLE_VIDEO',v)
ann=root/'training_inventory'/v['annotation_path'].removeprefix('pp_train_data/')
if not ann.exists():ann=root/'training_inventory/pp'/v['annotation_path'].removeprefix('pp_train_data/')
d=json.loads(ann.read_text(encoding='utf-8'))
print('ANNOTATION_FIELDS',list(d))
print('FRAME_EXAMPLE',d['frames'][0])
