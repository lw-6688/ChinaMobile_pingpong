"""Validate one predefined, lightly weighted scene crop on source holdouts."""
from pathlib import Path
import json, time
import cv2, numpy as np
import onnxruntime as ort

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--analysis-root', type=Path, required=True)
ap.add_argument('--repo', type=Path, required=True)
args = ap.parse_args()
BASE, REPO = args.analysis_root, args.repo
OUT = BASE / 'round11_small_changes'
OUT.mkdir(exist_ok=True)
DATA = BASE.parent / 'tools/bb/clf_data'
SPLIT = json.loads((BASE / 'precision_plan/basketball_training_split.json').read_text(encoding='utf-8'))
mapping = {row['video_id']: row['split'] for row in SPLIT['videos']}
rows = [row for row in json.loads((DATA / 'labels.json').read_text(encoding='utf-8')) if mapping[row['video_id']] == 'val']
assert len(rows) == 1800
options = ort.SessionOptions()
options.intra_op_num_threads = 4
options.inter_op_num_threads = 1
options.add_session_config_entry('session.intra_op.allow_spinning', '0')
options.add_session_config_entry('session.inter_op.allow_spinning', '0')
session = ort.InferenceSession(str(REPO / 'participant/basketball/participant/weights/clf.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
mean = np.array([.485, .456, .406], np.float32)
std = np.array([.229, .224, .225], np.float32)
cv2.setNumThreads(1)


def predict(image):
    image = cv2.resize(image, (224, 126)).astype(np.float32) / 255.
    tensor = np.ascontiguousarray(((image - mean) / std).transpose(2, 0, 1)[None])
    original = float(session.run(None, {input_name: tensor})[0][0, 0])
    reflected = float(session.run(None, {input_name: np.ascontiguousarray(tensor[..., ::-1])})[0][0, 0])
    return (original + reflected) / 2


start = time.monotonic()
baseline, cropped, labels = [], [], []
for index, row in enumerate(rows):
    image = cv2.imdecode(np.fromfile(DATA / 'frames' / row['file'], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    dy, dx = max(1, round(height * .01)), max(1, round(width * .01))
    baseline.append(predict(image))
    cropped.append(predict(image[dy:height-dy, dx:width-dx]))
    labels.append(row['label'])
    if (index + 1) % 300 == 0:
        print('SOURCE_SCENE_VIEW_PROGRESS', index + 1, round(time.monotonic() - start, 2), flush=True)
baseline, cropped, labels = np.array(baseline), np.array(cropped), np.array(labels)
with np.load(BASE / 'round10_small_changes/scene_finetune/held_out_probabilities.npz') as reference:
    assert np.array_equal(labels, reference['labels'])
    error = float(np.max(np.abs(baseline - reference['updated'])))
assert error < 1e-4, error
blended = .9 * baseline + .1 * cropped


def measure(probability):
    threshold = float(np.quantile(probability[labels == 1], .99))
    return {'threshold': threshold, 'game_correct': int(np.sum(probability[labels == 1] <= threshold)), 'non_game_correct': int(np.sum(probability[labels == 0] > threshold))}


before, after = measure(baseline), measure(blended)
assert before['game_correct'] == 1573 and before['non_game_correct'] == 201
report = {'source': '1800 official source validation frames from six held-out games; no public frames or annotations used for calibration', 'predefined_crop_removed_each_border_fraction': .01, 'predefined_crop_probability_weight': .1, 'model_weights_unchanged': True, 'original_and_reflection_views_each_crop': True, 'extra_classifier_passes_per_frame': 2, 'baseline': before, 'source_validation': after, 'baseline_probability_max_error': error, 'eligible_for_full_evaluation': after['game_correct'] >= before['game_correct'] and after['non_game_correct'] > before['non_game_correct'], 'seconds': time.monotonic() - start}
np.savez_compressed(OUT / 'scene_view_probabilities.npz', baseline=baseline, cropped=cropped, blended=blended, labels=labels)
(OUT / 'scene_view_source_research.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('SOURCE_SCENE_VIEW_COMPLETE', json.dumps(report), flush=True)
