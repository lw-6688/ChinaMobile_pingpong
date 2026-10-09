set -euo pipefail
for variant in player_v2 player_scene_v1 player_scene_v2 player_reid_v4; do
    if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
    CODEX_BB_VARIANT="$variant" CODEX_BB_DECODER=gpu CODEX_BB_CACHE=/participant/codex_bb/train_player_v1/new_detector/trt_cache bash /participant/codex_bb/run_bb_eval.sh
done
