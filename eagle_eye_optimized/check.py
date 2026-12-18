"""Offline launcher, outside the integrity-protected task tree."""
import argparse,json,sys,subprocess,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TASK=ROOT/'participant/pingpang'

def verify(folder, manifest):
    data=json.loads(manifest.read_text())['videos']
    status=json.loads((folder/'run_status.json').read_text())
    got=status['videos']
    if not data or status['status']!='ok' or len(got)!=len(data):
        raise ValueError('Incomplete run')
    for video,row in zip(data,got):
        if (row['status']!='ok' or row['video_id']!=video['video_id']
            or row['frames']!=video['n_frames'] or row['frames']<=0):
            raise ValueError(f"Skipped, failed or truncated: {video['video_id']}")
    sys.path.insert(0,str(TASK))
    from validate import validate_predictions
    from core.dataset import load_manifest
    check=validate_predictions(folder/'predictions.jsonl',load_manifest(manifest))
    if check['n_errors'] or check['n_lines']!=sum(row['predictions'] for row in got):
        raise ValueError(check)
    print('PASS',status['totals'], 'warnings',check['n_warnings'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=ROOT/'tests/cases')
    p.add_argument('--output',type=Path)
    p.add_argument('--backend',choices=['cpu','cuda','trt'],default='cpu')
    p.add_argument('--decoder',choices=['cpu','gpu'],default='cpu')
    p.add_argument('--timeout',type=int,default=7200)
    p.add_argument('--verify-only',type=Path)
    args=p.parse_args()
    src=args.input.resolve()
    manifest=src/'manifest.json'
    if args.verify_only:
        return verify(args.verify_only,manifest)
    if not manifest.is_file():p.error('Missing manifest.json')
    subprocess.run([sys.executable,str(TASK/'integrity.py'),'--verify'],check=True)
    dest=args.output or Path(tempfile.mkdtemp(prefix='review-',dir=Path.cwd()))
    dest.mkdir(exist_ok=True,parents=True)
    if any(dest.iterdir()):p.error('Use an empty output folder')
    print('Output:',dest.resolve(),flush=True)
    rc=subprocess.call([sys.executable,str(TASK/'run.py'),'--input',str(src),'--output',str(dest),
                        '--decoder',args.decoder,'--timeout-sec',str(args.timeout)],
                       env=dict(os.environ,PP_BACKEND=args.backend))
    if rc:
        log=dest/'run.log'
        if log.exists():print(log.read_text()[-2200:],file=sys.stderr)
        raise SystemExit(rc)
    verify(dest,manifest)
    from review import build
    build(src,dest)
if __name__=='__main__':main()
