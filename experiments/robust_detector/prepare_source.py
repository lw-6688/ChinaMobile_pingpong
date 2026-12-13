"""Stage official training videos at the V6 detector input resolution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def prepare_clip(archive_path, directory, video):
    name = video['video_id']
    destination = directory / f'{name}.mp4'
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=directory) as scratch:
        source = Path(scratch) / 'original.mp4'
        source.write_bytes(archive.read('pp_train_data/' + video['video_path']))
        annotation = json.loads(archive.read(video['annotation_path']))
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '1', '-i', str(source),
            '-vf', 'scale=512:288:flags=bilinear', '-an', '-c:v', 'libx264',
            '-preset', 'veryfast', '-crf', '17', '-threads', '1', str(destination),
        ], check=True)
    expected = video['n_frames']
    actual = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=nb_frames', '-of', 'csv=p=0', str(destination),
    ], text=True)
    if int(actual.strip()) != expected:
        raise ValueError(f'{name}: expected {expected} frames, received {actual.strip()}')
    centers = {}
    for frame in annotation['frames']:
        boxes = [box for item in frame['annotations'] if item['label'] == 'ball'
                 for box in item['bbox_xyxy']]
        if len(boxes) > 1:
            continue
        if boxes:
            x1, y1, x2, y2 = boxes[0]
            centers[frame['frame_id']] = [256 * (x1 + x2) / video['width'],
                                          144 * (y1 + y2) / video['height']]
        else:
            centers[frame['frame_id']] = None
    return {'video': destination.name, 'group': video['source_group'],
            'split': video['split'], 'frames': expected, 'centers': centers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'split', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.split.read_text(encoding='utf-8'))
    assert not set(plan['train_source_groups']) & set(plan['val_source_groups'])
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(prepare_clip, args.archive, args.output, video)
                for video in plan['videos']]
        videos = [job.result() for job in jobs]
    (args.output / 'source.json').write_text(json.dumps(videos), encoding='utf-8')
    print(f'Prepared {len(videos)} official training clips.', flush=True)


if __name__ == '__main__':
    main()
