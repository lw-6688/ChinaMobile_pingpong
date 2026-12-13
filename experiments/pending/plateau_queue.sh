#!/usr/bin/env bash
set -euo pipefail
cd /root/pingpong-finals
for ((i=0;i<215;i++)); do
    if test -s runs/r4-consensus-dark/score.json; then break; fi
    sleep 2
done
test -s runs/r4-consensus-dark/score.json
export PINGPONG_TASK=/root/pingpong-finals/release-r3-paddle/pingpang
bash run_release.sh r4-plateau-public participant.plateau_contact:Solution
for type in dark occlusion occlusion-holdout blur compression; do
    PINGPONG_INPUT="/root/pingpong-finals/stress-$type" bash run_release.sh "r4-plateau-$type" participant.plateau_contact:Solution
done
PINGPONG_INPUT=/root/pingpong-finals/openttgames bash run_release.sh r4-plateau-open participant.plateau_contact:Solution
