set -euo pipefail
tail -n 30 /participant/codex_bb/train_player_v1/old_eval.log
if [ -f /participant/codex_bb/train_player_v1/train.log ]; then tail -n 15 /participant/codex_bb/train_player_v1/train.log; fi
find /participant/tools/bb/out/round3_stride5/trt_cache /participant/codex_bb/train_player_v1/old_detector/trt_cache -name '*.engine' -printf '%p %s\n'
