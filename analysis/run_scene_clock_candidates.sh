set -euo pipefail
export PYTHONUTF8=1
export PYTHONPATH=/participant:/participant/basketball
/opt/conda/envs/conda_env/bin/python3 /participant/codex_bb/round6/validate_scene_clock.py
ROUND2_SOLUTION=round6_bb_clock.solution:Solution ROUND2_POINTER=latest_round6_clock.txt bash /participant/codex_bb/run_round6_basketball.sh
ROUND2_SOLUTION=round6_bb_reset.solution:Solution ROUND2_POINTER=latest_round6_reset.txt bash /participant/codex_bb/run_round6_basketball.sh
