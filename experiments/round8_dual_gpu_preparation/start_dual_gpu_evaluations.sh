set -euo pipefail
export PYTHONUTF8=1
export PATH=/opt/conda/envs/conda_env/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cublas/lib:/opt/conda/envs/conda_env/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}
python3 /participant/pingpang/scripts/check_env.py
python3 /participant/basketball/scripts/check_env.py
DUAL_TASK=pingpang DUAL_VARIANT=baseline DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=pingpang DUAL_VARIANT=candidate DUAL_SOLUTION=dual_pp.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=basketball DUAL_VARIANT=baseline DUAL_SOLUTION=participant.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
DUAL_TASK=basketball DUAL_VARIANT=candidate DUAL_SOLUTION=dual_bb.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
