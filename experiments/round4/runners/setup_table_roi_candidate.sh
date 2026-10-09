set -euo pipefail
export PYTHONUTF8=1
/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil
src=Path('/participant/pingpang/participant');dst=Path('/participant/round4_pp_table_roi')
assert not dst.exists();shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
Path('/participant/codex_pp/round4').mkdir(exist_ok=True)
p=dst/'solution.py';text=p.read_text(encoding='utf-8').replace('from .flip_ball_vote_detector import FlipBallDetector as VotingBallDetector','from .table_roi_ball_detector import TableRoiBallDetector as VotingBallDetector')
text=text.replace('reliable_middle_with_original_and_reflected_gap_votes','original_reflected_and_detected_table_roi_gap_votes')
text=text.replace('self.table_boxes.append((frame_meta["frame_id"], box, frame_meta["width"], frame_meta["height"]))','self.table_boxes.append((frame_meta["frame_id"], box, frame_meta["width"], frame_meta["height"]))\n            if box is not None:self.detector.table_box=box')
p.write_text(text,encoding='utf-8');print('TABLE_ROI_HIGHER_COMPUTE_CANDIDATE_READY',flush=True)
PY
