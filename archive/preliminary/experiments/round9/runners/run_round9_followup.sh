set -euo pipefail
for NAME in r9_bb_dense_ema r9_bb_dense_pool r9_bb_flip_cal; do
 DUAL_TASK=basketball DUAL_VARIANT=candidate DUAL_SOLUTION="$NAME.solution:Solution" bash /root/contest_staging/run_same_task_gpu_eval.sh
done
DUAL_TASK=pingpang DUAL_VARIANT=candidate DUAL_SOLUTION=r9_pp_roi_gap.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh
