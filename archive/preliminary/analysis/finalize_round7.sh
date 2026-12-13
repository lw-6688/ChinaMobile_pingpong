set -euo pipefail
export PYTHONUTF8=1
bash /participant/codex_bb/select_deploy_round7.sh
bash /participant/codex_bb/final_round7_repeats.sh
bash /participant/codex_bb/round7_checks.sh
bash /participant/codex_bb/package_round7.sh
