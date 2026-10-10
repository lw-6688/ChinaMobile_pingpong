"""Read-only attribution of the incumbent's remaining public validation errors."""
from pathlib import Path
from collections import defaultdict
import json, sys
import numpy as np

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--analysis-root', type=Path, required=True)
args = ap.parse_args()
BASE = args.analysis_root
OUT = BASE / 'round11_small_changes'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE.parent / 'tools'))
import bb_eval

gt = bb_eval.load_jsonl(BASE / 'snapshot_20261009/bb_gt.jsonl')
pred = bb_eval.load_jsonl(BASE / 'round10_small_changes/evaluations/r10_bb_repeat/predictions.jsonl')
manifest = bb_eval.load_manifest(BASE / 'snapshot_20261009/bb_manifest.json')
by_frame = defaultdict(list)
for row in gt:
    by_frame[(row['video_id'], row['frame_id'])].append(row)
by_pred = defaultdict(list)
for row in pred:
    by_pred[(row['video_id'], row['frame_id'])].append(row)
retained, relabeled, per_video = [], [], {}
for key in sorted(set(by_frame) | set(by_pred)):
    truth, predictions = by_frame[key], by_pred[key]
    pairs = bb_eval._match_frame([row['bbox'] for row in predictions], [row['bbox'] for row in truth]) if predictions and truth else []
    matched = {a: b for a, b in pairs}
    stats = per_video.setdefault(key[0], {'non_game_false_boxes': 0, 'game_false_boxes': 0, 'missed_boxes': 0, 'matched_boxes': 0})
    stats['matched_boxes'] += len(pairs)
    stats['missed_boxes'] += len(truth) - len(pairs)
    if truth:
        retained.extend(predictions)
        stats['game_false_boxes'] += len(predictions) - len(pairs)
    else:
        stats['non_game_false_boxes'] += len(predictions)
    for index, row in enumerate(predictions):
        # GT-derived identities are for attribution only, never inference.
        identifier = truth[matched[index]]['track_id'] if index in matched else 100000 + row['track_id']
        relabeled.append({**row, 'track_id': identifier})

scenarios = {}
for name, rows in [('incumbent', pred), ('diagnostic_perfect_non_game_gate', retained), ('diagnostic_perfect_identity', relabeled)]:
    score = bb_eval.eval_dataset(rows, gt, manifest, fp_strict=True)
    scenarios[name] = {key: score[key] for key in ('tp', 'fp', 'fn', 'idsw', 'idtp', 'idf1', 'mota', 'effect_score_75')}
assert scenarios['incumbent']['effect_score_75'] == 65.141
rows = json.loads((BASE.parent / 'tools/bb/clf_data/labels.json').read_text(encoding='utf-8'))
split = json.loads((BASE / 'precision_plan/basketball_training_split.json').read_text(encoding='utf-8'))
mapping = {row['video_id']: row['split'] for row in split['videos']}
val = [row for row in rows if mapping[row['video_id']] == 'val']
with np.load(BASE / 'round10_small_changes/scene_finetune/held_out_probabilities.npz') as cache:
    baseline, updated, labels = cache['baseline'], cache['updated'], cache['labels']
assert len(val) == len(updated) == 1800
assert np.array_equal(labels, [row['label'] for row in val])
threshold0 = float(np.quantile(baseline[labels == 1], .99))
threshold1 = float(np.quantile(updated[labels == 1], .99))
classification0, classification1 = baseline > threshold0, updated > threshold1
source_errors = defaultdict(lambda: {'game_errors': 0, 'non_game_errors': 0, 'frames': 0, 'decision_changes': 0})
for i, row in enumerate(val):
    stats = source_errors[row['video_id']]
    stats['frames'] += 1
    stats['decision_changes'] += int(classification0[i] != classification1[i])
    if classification1[i] != (labels[i] == 0):
        stats['game_errors' if labels[i] == 1 else 'non_game_errors'] += 1
report = {'diagnostic_only': True, 'gt_derived_outputs_never_used_for_inference_or_training': True, 'public_validation_not_hidden_test_prediction': True, 'public_error_counts': per_video, 'gt_oracle_scenarios': scenarios, 'source_game_holdout_errors': dict(source_errors), 'source_decision_changes_from_round10': int(np.sum(classification0 != classification1)), 'next_trial': 'Continue the same final three parameter tensors with half learning rate and unchanged original-anchor cumulative 0.5% bound.'}
(OUT / 'incumbent_error_attribution.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print('INCUMBENT_ERROR_ATTRIBUTION', json.dumps({'public_errors': per_video, 'diagnostic_effect_scores': {name: result['effect_score_75'] for name, result in scenarios.items()}, 'source_decision_changes': report['source_decision_changes_from_round10']}, ensure_ascii=False), flush=True)
