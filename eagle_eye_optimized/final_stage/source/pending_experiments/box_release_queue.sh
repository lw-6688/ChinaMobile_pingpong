#!/usr/bin/env bash
set -euo pipefail
cd /root/pingpong-finals
for ((i=0;i<530;i++)); do
    if test -s runs/r4-dim-open/score.json; then break; fi
    sleep 2
done
test -s runs/r4-dim-open/score.json
export PINGPONG_TASK=/root/pingpong-finals/release-r4-box/pingpang
bash run_release.sh --check-solution >r4-box-final-check.log 2>&1
bash run_release.sh r4-box-final-1
bash run_release.sh r4-box-final-2
PINGPONG_INPUT=/root/pingpong-finals/stress-occlusion bash run_release.sh r4-box-final-occlusion
