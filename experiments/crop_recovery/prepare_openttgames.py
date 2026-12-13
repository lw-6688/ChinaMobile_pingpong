"""Build a frozen 30 fps evaluation pair from OpenTTGames test recordings 2 and 3."""

import argparse
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


def video_info(path):
    output = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,avg_frame_rate,nb_frames', '-of', 'json', str(path),
    ])
    return json.loads(output)['streams'][0]


def prepare(source_dir, output_dir):
    views = ('opentt-clean', 'opentt-degraded')
    for view in views:
        (output_dir / view / 'videos').mkdir(parents=True, exist_ok=True)
    videos, labels = [], []
    for video_id in ('test_2', 'test_3'):
        source = source_dir / f'{video_id}.mp4'
        info = video_info(source)
        if info['avg_frame_rate'] != '120/1':
            raise ValueError(f'{video_id}: expected 120 fps, received {info}')
        frame_count = (int(info['nb_frames']) + 3) // 4
        relative_path = f'videos/{video_id}.mp4'
        sample = r'select=not(mod(n\,4)),setpts=N/(30*TB)'
        graph = f'[0:v]{sample},split=2[clean][base];[base]gblur=sigma=1.2[degraded]'
        command = ['ffmpeg', '-v', 'error', '-y', '-threads', '2', '-i', str(source),
                   '-filter_complex_threads', '2', '-filter_complex', graph]
        for view, stream, crf in zip(views, ('clean', 'degraded'), ('20', '34')):
            command += ['-map', f'[{stream}]', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', crf, '-threads', '2', '-r', '30',
                        str(output_dir / view / relative_path)]
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
        for view in views:
            actual = video_info(output_dir / view / relative_path)
            if int(actual['nb_frames']) != frame_count or actual['avg_frame_rate'] != '30/1':
                raise ValueError(f'{view}/{video_id}: unexpected resampling: {actual}')

        with ZipFile(source_dir / f'{video_id}.zip') as archive:
            events = json.loads(archive.read('events_markup.json'))
            centers = json.loads(archive.read('ball_markup.json'))
        count = 0
        for source_frame, event in events.items():
            if event != 'bounce':
                continue
            center = centers[source_frame]
            if min(center['x'], center['y']) < 0:
                continue
            frame_id = min(frame_count - 1, (int(source_frame) + 2) // 4)
            labels.append({'video_id': video_id, 'frame_id': frame_id, 'valid': True, **center})
            count += 1
        videos.append({'video_id': video_id, 'path': relative_path, 'angle': 'OpenTTGames',
                       'fps': 30, 'width': info['width'], 'height': info['height'],
                       'n_frames': frame_count, 'n_valid_landings': count})
        print(video_id, frame_count, count, flush=True)

    for view in views:
        directory = output_dir / view
        (directory / 'manifest.json').write_text(
            json.dumps({'name': view, 'videos': videos}, indent=2), encoding='utf-8',
        )
        (directory / 'gt_public.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in labels), encoding='utf-8',
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    arguments = parser.parse_args()
    prepare(arguments.source_dir, arguments.output_dir)
