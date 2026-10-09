"""Keep established motion association; only reconnect unmatched tracks with strong appearance."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
for name in ['reid_v2','player_reid_v2']:
    base=ROOT/'basketball_candidates'/('reid_v1' if name=='reid_v2' else 'player_reid_v1')
    target=ROOT/'basketball_candidates'/name;target.mkdir(exist_ok=True)
    for p in base.glob('*.py'):shutil.copy2(p,target/p.name)
    path=target/'reid_tracker.py';source=path.read_text(encoding='utf-8')
    start=source.index('    def _associate(');end=source.index('\n    def update(',start)
    method='''    def _associate(self,dets,det_idx,trk_idx,iou_th,allow_center=False):
        recent=[t for t in trk_idx if self.tracks[t].time_since_update<=30]
        return super()._associate(dets,det_idx,recent,iou_th,allow_center)
'''
    source=source[:start]+method+source[end:]
    path.write_text(source,encoding='utf-8')
print('CONSERVATIVE_APPEARANCE_CANDIDATES_READY')
