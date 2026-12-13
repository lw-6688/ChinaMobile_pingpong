from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
dest=root/'pingpang_buffered';dest.mkdir(exist_ok=True)
for p in (root/'candidate').glob('*.py'):shutil.copy2(p,dest/p.name)
shutil.copy2(root/'basketball_candidates/runtime.py',dest/'runtime.py')
p=dest/'solution.py';code=p.read_text(encoding='utf-8')
code=code.replace('from .landing_events import detect_events','from .landing_events import detect_events\nfrom .runtime import BufferedTrtInfer')
code=code.replace('self.detector = BallDetector(model.infer, onnx)',
                  'self._infer = BufferedTrtInfer(model)\n        self.detector = BallDetector(self._infer, onnx, input_buffer=self._infer.input_array)')
code=code.replace('context.info["landing_method"] = "projected_velocity_change"',
                  'context.info["landing_method"] = "projected_velocity_change"\n        context.info["runtime"] = "persistent_buffers"')
assert 'input_buffer=self._infer.input_array' in code
p.write_text(code,encoding='utf-8')
p=dest/'ball_detector.py';code=p.read_text(encoding='utf-8')
code=code.replace('def __init__(self, infer_fn, onnx_path: str | Path):',
                  'def __init__(self, infer_fn, onnx_path: str | Path, input_buffer=None):')
code=code.replace('self._infer = infer_fn',
                  'self._infer = infer_fn\n        self._input_buffer = (input_buffer if input_buffer is not None else\n                              np.empty((1, 9, IN_H, IN_W), np.float32))')
code=code.replace('inp = np.concatenate(self._buf, axis=0)[None]  # (1,9,288,512)',
                  'np.concatenate(self._buf, axis=0, out=self._input_buffer[0])\n        inp = self._input_buffer  # (1,9,288,512), reused across frames')
assert 'out=self._input_buffer[0]' in code
p.write_text(code,encoding='utf-8')
print('Buffered pingpong candidate prepared')
