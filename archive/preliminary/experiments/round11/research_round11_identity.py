"""Small ambiguity-margin changes checked on source-game holdouts only."""
from pathlib import Path
from collections import defaultdict, Counter
import json, sys, hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--analysis-root', type=Path, required=True)
ap.add_argument('--repo', type=Path, required=True)
args = ap.parse_args()
BASE, REPO = args.analysis_root, args.repo
OUT = BASE / 'round11_small_changes'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO / 'participant/basketball'))
from participant import robust_sequence_tracker as tracker

rows = [json.loads(line) for line in (BASE / 'precision_plan/reid_crops_highres/samples.jsonl').read_text(encoding='utf-8').splitlines()]
rows = [row for row in rows if row['split'] == 'val']
assert len(rows) == 7230
with np.load(BASE / 'precision_plan/round5/basketball/held_out_half_features.npz') as cache:
    features = cache['half']
options = json.loads((REPO / 'participant/basketball/participant/configs/sequence.json').read_text(encoding='utf-8'))
videos = defaultdict(list)
for index, row in enumerate(rows):
    videos[row['video_id']].append(index)

original_stitch = tracker.stitch
results = {}
for margin in [.03, .029, .031]:
    def adjusted_stitch(*args, **kwargs):
        return original_stitch(*args, **{**kwargs, 'margin': margin})
    tracker.stitch = adjusted_stitch
    correct = total = 0
    per_video = {}
    for video_id, indices in videos.items():
        frames = np.array([rows[i]['frame_id'] for i in indices])
        boxes = np.array([rows[i]['bbox'] + [1.] for i in indices], np.float32)
        probability = np.ones(int(frames.max()) + 1, np.float32)
        for frame in np.unique(frames):
            probability[max(0, frame - 5):min(len(probability), frame + 6)] = 0
        predictions, details = tracker.track_sequence(frames, boxes, features[indices], probability, options)
        truth = defaultdict(list)
        for i in indices:
            truth[rows[i]['frame_id']].append(i)
        pairs = Counter()
        for row in predictions:
            i = min(truth[row['frame_id']], key=lambda i: np.linalg.norm(np.array(rows[i]['bbox']) - row['bbox']))
            assert np.max(np.abs(np.array(rows[i]['bbox']) - row['bbox'])) < 1e-3
            pairs[(row['track_id'], rows[i]['track_id'])] += 1
        predicted_ids = sorted({a for a, b in pairs})
        truth_ids = sorted({b for a, b in pairs})
        table = np.array([[pairs[(a, b)] for b in truth_ids] for a in predicted_ids])
        a, b = linear_sum_assignment(-table)
        hits = int(table[a, b].sum())
        count = int(table.sum())
        correct += hits
        total += count
        per_video[video_id] = {'correct': hits, 'rows': count, 'links': len(details['links'])}
    results[str(margin)] = {'correct_identity_rows': correct, 'returned_rows': total, 'identity_accuracy': correct / total, 'per_video': per_video}
    print('SOURCE_IDENTITY_MARGIN', margin, correct, total, flush=True)
tracker.stitch = original_stitch
assert results['0.03']['correct_identity_rows'] == 6018 and results['0.03']['returned_rows'] == 6878
baseline = results['0.03']
eligible = [float(key) for key, result in results.items() if key != '0.03' and result['returned_rows'] == baseline['returned_rows'] and result['correct_identity_rows'] > baseline['correct_identity_rows']]
report = {'source': '7230 source validation crops from six held-out training games; ground-truth boxes are a tracking proxy, not full detector validation', 'source_games_disjoint': True, 'public_used_for_calibration': False, 'margin_relative_change_max': 1 / 30, 'results': results, 'eligible_margins': eligible, 'incumbent_scene_model_unchanged': True}
(OUT / 'identity_source_research.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('SOURCE_IDENTITY_RESEARCH_COMPLETE', json.dumps({'eligible_margins': eligible}), flush=True)
