set -euo pipefail
if ! nvidia-smi > /participant/codex_bb/candidate_gpu_check.txt 2>&1; then
    bash /participant/codex_bb/restore_assigned_gpu.sh
fi
CODEX_BB_VARIANT=reid_v2 CODEX_BB_DECODER=gpu bash /participant/codex_bb/run_bb_eval.sh
