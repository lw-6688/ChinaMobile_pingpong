from pathlib import Path
import shutil
root=Path(__file__).resolve().parent/'basketball_candidates'
out=root/'gate_buffered';out.mkdir(exist_ok=True)
for p in (root/'gate_fast').glob('*.py'):shutil.copy2(p,out/p.name)
shutil.copy2(root/'runtime.py',out/'runtime.py')
code=(out/'solution.py').read_text(encoding='utf-8')
code=code.replace('from .tracker import IoUTracker','from .tracker import IoUTracker\nfrom .runtime import BufferedTrtInfer, buffered_detector')
code=code.replace('Path(__file__).resolve().parents[1] / "weights" / "clf.onnx"',
                  'Path(__file__).resolve().parent / "weights" / "clf.onnx"')
code=code.replace('model, backend = None, None','model, backend = None, None\n        buffered = None')
code=code.replace('infer = model.infer','buffered = BufferedTrtInfer(model)\n            infer = buffered')
code=code.replace('self.det = PlayerDetector(infer, input_size=(IN_H, IN_W), classes=CLASSES,\n                                  layout="e2e")',
                  'DetectorClass = buffered_detector(PlayerDetector)\n'
                  '        self.det = DetectorClass(infer, input_size=(IN_H, IN_W), classes=CLASSES,\n'
                  '                                 layout="e2e", input_buffer=buffered.input_array if buffered else None)')
assert 'DetectorClass(infer' in code and 'infer = buffered' in code
(out/'solution.py').write_text(code,encoding='utf-8')
print('Buffered basketball candidate prepared')
