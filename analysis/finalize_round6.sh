set -euo pipefail
export PYTHONUTF8=1
bash /participant/codex_bb/select_deploy_round6.sh
bash /participant/codex_bb/final_round6_repeats.sh
bash /participant/codex_bb/round6_checks.sh
bash /participant/codex_bb/package_round6.sh
