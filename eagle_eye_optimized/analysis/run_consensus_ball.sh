set -euo pipefail
export PYTHONUTF8=1
PY=/opt/conda/envs/conda_env/bin/python3
"$PY" - <<'PY'
from pathlib import Path
p=Path('/participant/round2_pp_vote/solution.py');source=p.read_text(encoding='utf-8')
source=source.replace('from .ball_detector import IN_H, IN_W, BallDetector','from .ball_detector import IN_H, IN_W\nfrom .ball_vote_detector import VotingBallDetector')
source=source.replace('self.detector = BallDetector(', 'self.detector = VotingBallDetector(')
source=source.replace('max(0, frame_meta["frame_id"]-1)', 'd["frame_id"]')
source=source.replace('events = detect_events(self.trajectory)', 'for d in self.detector.flush():\n            self.trajectory.append((d["frame_id"], d["x"], d["y"], d["conf"]))\n        events = detect_events(self.trajectory)')
source=source.replace('context.info["table_filter"] = True','context.info["table_filter"] = True\n        context.info["ball_fusion"] = "aligned_three_window_consensus"')
p.write_text(source,encoding='utf-8');print('CONSENSUS_BALL_FUSION_CANDIDATE_READY',flush=True)
PY
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_consensus.txt
CODEX_SOLUTION=round2_pp_vote.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round2_consensus.txt
cp /participant/codex_pp/latest_before_consensus.txt /participant/codex_pp/latest_verified_run.txt
