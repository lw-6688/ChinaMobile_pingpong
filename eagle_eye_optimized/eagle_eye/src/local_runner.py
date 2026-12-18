"""Standalone bridge for the bundled 512x288 camera and manifest pipelines."""
import os
from pathlib import Path
from core.types import VideoMeta, RunContext
from core.dataset import load_manifest
from participant import solution_v6, pose_streaming_trial
from participant.solution import Solution
import json

DATA = Path.cwd()
CLIPS = ()
CpuWristReview = pose_streaming_trial.WristReview

def execute(args, pipeline, stages):
    if args.variant not in ('pipeline','three-stage') or args.ball_input!='512x288':
        raise ValueError('Use three-stage --ball-input 512x288 with the bundled ONNX weights')
    if args.inject_rally or args.pose_dir or args.cuda_graph:
        raise ValueError('External Jetson harness required for inject-rally, split pose or CUDA Graph')
    if args.manifest is None and args.camera_index is None:
        raise ValueError('Provide --manifest or --camera-index')
    if args.views!='both':
        from functools import partial
        from adaptive_views import AdaptiveDetector
        solution_v6.VotingBallDetector=partial(AdaptiveDetector,policy=args.views,early_retry=args.early_retry)
    os.environ.setdefault("PP_BACKEND","cpu")
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    if any((dest/f).exists() for f in ('online.jsonl','analysis.jsonl','predictions.jsonl')):
        raise FileExistsError('Choose a new output directory')
    if args.manifest:
        videos=load_manifest(args.manifest)
        for video in videos:
            video.path=str((args.manifest.resolve().parent / video.path).resolve())
            if args.save_track and (not video.video_id or Path(video.video_id).name!=video.video_id):
                raise ValueError('Unsafe track file name')
    else:
        w,h=(1920,1080) if args.size=='1080p' else (1280,720)
        videos=[VideoMeta('live_camera','',args.angles[0],30,w,h,args.frames or 450)]
    if not videos: raise ValueError('Empty manifest')
    ctx=RunContext(str(DATA),str(dest),'cpu')
    solution=Solution()
    solution.prepare(ctx)
    stats=[]
    try:
        with (dest/'predictions.jsonl').open('x') as f:
            for v in videos:
                rows,result=pipeline(solution,v.video_id,v.angle,v.path,0,v.n_frames,
                                     size=(v.width,v.height),source_video=v)
                for row in rows:
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                stats.append(result)
        (dest/'pipeline.json').write_text(json.dumps(dict(info=ctx.info,videos=stats),indent=2))
    finally:
        solution.detector.pool.shutdown(wait=True)
