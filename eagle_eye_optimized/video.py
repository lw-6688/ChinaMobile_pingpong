"""Build a local single-video manifest from a complete decode, then run the checked pipeline."""
from pathlib import Path
import sys,subprocess,argparse,tempfile,json
import av
p=argparse.ArgumentParser()
p.add_argument('video',type=Path)
p.add_argument('--angle',choices=['0','45','90'],required=True)
p.add_argument('--backend',choices=['cpu','cuda','trt'],default='cpu')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
video=a.video.resolve(strict=True)
with av.open(str(video)) as stream:
    v=stream.streams.video[0]
    count=sum(1 for _ in stream.decode(v))
    if not count or not v.average_rate: p.error('Cannot determine frame count or fps')
    item=dict(video_id='match',path=str(video),angle=a.angle,width=v.width,height=v.height,
              n_frames=count,fps=max(1,round(float(v.average_rate))))
with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp)/'manifest.json').write_text(json.dumps({'videos':[item]}))
    sys.exit(subprocess.call([sys.executable,str(Path(__file__).with_name('check.py')),
        '--input',tmp,'--output',str(a.output),'--backend',a.backend]))
