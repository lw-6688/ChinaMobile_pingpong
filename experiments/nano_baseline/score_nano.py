#!/usr/bin/env python3
"""Score Nano landing predictions against a local, zero-based annotation export."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from pp_eval import eval_video, load_jsonl  # noqa: E402


def grouped_events(rows, videos, *, ground_truth=False):
    grouped = defaultdict(list)
    for row in rows:
        clip = videos[row['video_id']]
        frame = row['frame_id']
        start, stop = clip['evaluation_frames']
        ignored = any(first <= frame <= last for first, last in clip['ignore_frames'])
        if start <= frame <= stop and not ignored and (not ground_truth or row.get('valid', True)):
            grouped[row['video_id']].append((frame, row['x'], row['y']))
    return grouped


def aggregate(rows):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ('tp', 'fp', 'fn'))
    return {
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--gt', type=Path, required=True)
    parser.add_argument('--scope', type=Path, default=Path(__file__).with_name('training_split.json'))
    args = parser.parse_args()
    videos = json.loads(args.scope.read_text(encoding='utf-8'))['videos']
    predictions = grouped_events(load_jsonl(args.pred), videos)
    truth = grouped_events(load_jsonl(args.gt), videos, ground_truth=True)
    results = {
        scope['angle']: aggregate([eval_video(predictions[video_id], truth[video_id], [])])
        for video_id, scope in videos.items()
    }
    print(json.dumps({'overall': aggregate(list(results.values())), 'per_angle': results}, indent=2))


if __name__ == '__main__':
    main()
