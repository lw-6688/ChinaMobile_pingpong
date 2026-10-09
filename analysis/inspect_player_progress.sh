set -euo pipefail
python3 - <<'PY'
from pathlib import Path
log=Path('/participant/codex_bb/train_player_v1/train.log')
lines=log.read_text(encoding='utf-8',errors='replace').replace('\r','\n').splitlines()
print('PLAYER_TRAINING_LAST_LINES','\n'.join(lines[-8:]))
p=Path('/participant/codex_bb/train_player_v1/runs/player_v1/results.csv')
if p.exists():print('PLAYER_EPOCH_RESULTS',p.read_text()[-1800:])
p=Path('/participant/codex_bb/train_player_v1/runs/player_v1/weights')
if p.exists():print('CHECKPOINTS',[(x.name,x.stat().st_size) for x in p.iterdir()])
PY
