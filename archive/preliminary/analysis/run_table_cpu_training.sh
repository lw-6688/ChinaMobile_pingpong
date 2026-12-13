set -euo pipefail
mkdir -p /participant/codex_pp/train_table_v1
/opt/conda/envs/conda_env/bin/python3 /participant/codex_pp/train_table_cpu.py > /participant/codex_pp/train_table_v1/train.log 2>&1
tail -n 3 /participant/codex_pp/train_table_v1/train.log
