set -euo pipefail
export PYTHONUTF8=1
if ! /opt/conda/envs/conda_env/bin/python3 -c 'import torch;assert torch.cuda.is_available();torch.zeros(1,device="cuda")'; then bash /participant/codex_bb/restore_assigned_gpu.sh; fi
cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_before_round6_contact.txt
trap 'cp /participant/codex_pp/latest_before_round6_contact.txt /participant/codex_pp/latest_verified_run.txt' EXIT
for name in smooth95 smooth90 speed_only noise95; do
    CODEX_SOLUTION=round6_pp_${name}.solution:Solution CODEX_PP_DECODER=gpu bash /participant/codex_pp/run_gpu_eval.sh
    cp /participant/codex_pp/latest_verified_run.txt /participant/codex_pp/latest_round6_${name}.txt
done
