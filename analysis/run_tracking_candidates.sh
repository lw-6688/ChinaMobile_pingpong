set -euo pipefail
PY=/opt/conda/envs/conda_env/bin/python3
for variant in reid_v1 camera_v1 player_v1 player_reid_v1; do
    if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then
        bash /participant/codex_bb/restore_assigned_gpu.sh
    fi
    cache=/participant/tools/bb/out/round3_stride5/trt_cache
    case "$variant" in player*) cache=/participant/codex_bb/train_player_v1/new_detector/trt_cache;; esac
    CODEX_BB_VARIANT="$variant" CODEX_BB_DECODER=gpu CODEX_BB_CACHE="$cache" bash /participant/codex_bb/run_bb_eval.sh
done
