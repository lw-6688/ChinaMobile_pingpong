set -euo pipefail
export PYTHONUTF8=1
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}
PY=/opt/conda/envs/conda_env/bin/python3
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
for TASK in basketball pingpang; do
  export PYTHONPATH=/participant:/participant/$TASK
  RUN=$(cat /participant/codex_bb/latest_active_gpu.txt)
  if [ "$TASK" = pingpang ]; then RUN=$(cat /participant/codex_pp/latest_verified_run.txt); fi
  mkdir -p /participant/$TASK/scripts/out_check_solution
  cp -an "$RUN/trt_cache" /participant/$TASK/scripts/out_check_solution/
  "$PY" /participant/$TASK/scripts/check_env.py > /participant/codex_bb/round2/${TASK}_environment_check.log 2>&1
  cat /participant/codex_bb/round2/${TASK}_environment_check.log
  "$PY" /participant/$TASK/scripts/check_solution.py --input /participant/$TASK/public_data --solution participant.solution:Solution > /participant/codex_bb/round2/${TASK}_solution_check.log 2>&1
  cat /participant/codex_bb/round2/${TASK}_solution_check.log
done
export PYTHONPATH=/participant:/participant/pingpang
"$PY" /participant/codex_pp/round2/validate_ball_voting.py
