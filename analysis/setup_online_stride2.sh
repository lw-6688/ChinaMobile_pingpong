/opt/conda/envs/conda_env/bin/python3 - <<'PY'
from pathlib import Path
import shutil
src=Path('/participant/round3_bb_online');dst=Path('/participant/round3_bb_online2')
assert not dst.exists();shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'solution.py';t=p.read_text(encoding='utf-8');assert 'fid%1==0' in t;p.write_text(t.replace('fid%1==0','fid%2==0'),encoding='utf-8')
root=Path('/participant/codex_bb');shutil.copy2(root/'latest_round3_candidate.txt',root/'latest_round3_online_dense.txt')
print('ONLINE_APPEARANCE_STRIDE2_READY',flush=True)
PY
