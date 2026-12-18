#!/usr/bin/env bash
set -euo pipefail
cd /root/pingpong-finals
export PINGPONG_TASK=/root/pingpong-finals/release-r3-paddle/pingpang
bash run_release.sh r4-trace-public participant.recovery_trace:Solution
PINGPONG_INPUT=/root/pingpong-finals/stress-occlusion bash run_release.sh r4-trace-occlusion participant.recovery_trace:Solution
PINGPONG_INPUT=/root/pingpong-finals/openttgames bash run_release.sh r4-trace-open participant.recovery_trace:Solution
bash run_release.sh r4-consensus-public participant.spatial_vote:Solution
PINGPONG_INPUT=/root/pingpong-finals/stress-occlusion bash run_release.sh r4-consensus-occlusion participant.spatial_vote:Solution
PINGPONG_INPUT=/root/pingpong-finals/stress-dark bash run_release.sh r4-consensus-dark participant.spatial_vote:Solution
