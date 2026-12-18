#!/usr/bin/env bash
set -euo pipefail
cd /root/pingpong-finals
for ((i=0;i<330;i++)); do
    if test -s runs/r4-plateau-open/score.json; then break; fi
    sleep 2
done
test -s runs/r4-plateau-open/score.json
export PINGPONG_TASK=/root/pingpong-finals/release-r3-paddle/pingpang
bash run_release.sh r4-box-public participant.box_occlusion:Solution
for type in dark occlusion occlusion-holdout blur compression; do
    PINGPONG_INPUT="/root/pingpong-finals/stress-$type" bash run_release.sh "r4-box-$type" participant.box_occlusion:Solution
done
PINGPONG_INPUT=/root/pingpong-finals/openttgames bash run_release.sh r4-box-open participant.box_occlusion:Solution
