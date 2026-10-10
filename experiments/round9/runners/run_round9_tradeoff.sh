set -euo pipefail
mkdir -p /participant/precision_tradeoff_round9
for SPEC in basketball:r9_bb_dense basketball:r9_bb_flip basketball:r9_bb_dense_flip pingpang:r9_pp_roi_weak pingpang:r9_pp_roi_all; do
 TASK=${SPEC%%:*};NAME=${SPEC#*:}
 DUAL_TASK="$TASK" DUAL_VARIANT=candidate DUAL_SOLUTION="$NAME.solution:Solution" bash /root/contest_staging/run_same_task_gpu_eval.sh
 cp "/participant/dual_eval/latest_${TASK}_candidate.txt" "/participant/precision_tradeoff_round9/${NAME}_run.txt"
done
printf 'ROUND9_FULL_CANDIDATE_COMPARISONS_FINISHED\n'
