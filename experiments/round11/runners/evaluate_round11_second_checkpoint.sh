set -euo pipefail
test -d /participant/r11_bb_scene_extra40
test ! -f /participant/small_changes_round11/r11_bb_scene_extra40_run.txt
DUAL_TASK=basketball DUAL_VARIANT=candidate DUAL_SOLUTION=r11_bb_scene_extra40.solution:Solution bash /root/contest_staging/run_same_task_gpu_eval.sh < /dev/null
cp /participant/dual_eval/latest_basketball_candidate.txt /participant/small_changes_round11/r11_bb_scene_extra40_run.txt
printf 'ROUND11_SECOND_CHECKPOINT_EVALUATION_COMPLETE\n'
