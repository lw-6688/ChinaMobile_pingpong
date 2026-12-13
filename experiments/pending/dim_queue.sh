#!/usr/bin/env bash
set -euo pipefail
cd /root/pingpong-finals
for ((i=0;i<420;i++)); do
    if test -s runs/r4-final-open/score.json; then break; fi
    sleep 2
done
test -s runs/r4-final-open/score.json
export PINGPONG_TASK=/root/pingpong-finals/release-r3-paddle/pingpang
bash run_release.sh r4-dim-public participant.dim_vote:Solution
for type in dark occlusion occlusion-holdout blur compression; do
    PINGPONG_INPUT="/root/pingpong-finals/stress-$type" bash run_release.sh "r4-dim-$type" participant.dim_vote:Solution
done
PINGPONG_INPUT=/root/pingpong-finals/openttgames bash run_release.sh r4-dim-open participant.dim_vote:Solution
