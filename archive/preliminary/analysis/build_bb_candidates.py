"""Create isolated basketball comparisons without changing the active entrypoint."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference_package/participant/basketball/participant'
OLD = ROOT / 'basketball_takeover'
DEST = ROOT / 'basketball_candidates'
DEST.mkdir(exist_ok=True)
(DEST / '__init__.py').write_text('', encoding='utf-8')
for variant in ['reference', 'kalman', 'opencode_v2', 'gate_fast']:
    out = DEST / variant
    out.mkdir(exist_ok=True)
    for name in ['__init__.py', 'base_solution.py', 'player_detector.py']:
        shutil.copy2(REF / name, out / name)
    shutil.copy2((REF if variant == 'reference' else OLD) / 'tracker.py', out / 'tracker.py')
    source = (REF if variant in ['reference', 'kalman'] else OLD) / 'solution.py'
    code = source.read_text(encoding='utf-8')
    if variant in ['opencode_v2', 'gate_fast']:
        code = code.replace('CLF_PATH = "/participant/tools/bb/clf.onnx"',
                            'from pathlib import Path\nCLF_PATH = str(Path(__file__).resolve().parents[1] / "weights" / "clf.onnx")')
    if variant == 'gate_fast':
        code = code.replace('self._clf = ort.InferenceSession(CLF_PATH, providers=["CPUExecutionProvider"])',
            'opts = ort.SessionOptions()\n'
            '            opts.intra_op_num_threads = 4\n'
            '            opts.inter_op_num_threads = 1\n'
            '            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL\n'
            '            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")\n'
            '            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")\n'
            '            self._clf = ort.InferenceSession(CLF_PATH, sess_options=opts, providers=["CPUExecutionProvider"])')
        assert 'opts.intra_op_num_threads = 4' in code
    (out / 'solution.py').write_text(code, encoding='utf-8')
with zipfile.ZipFile(ROOT.parent / 'participant.zip') as z:
    model = z.read('participant/basketball/participant/weights/player.onnx')
manifest = {'reference_player_sha256': hashlib.sha256(model).hexdigest(),
            'files': {str(p.relative_to(DEST)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in DEST.rglob('*.py')}}
(DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('Prepared isolated candidates:', ', '.join(['reference', 'kalman', 'opencode_v2', 'gate_fast']))
