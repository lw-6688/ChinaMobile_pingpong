"""Make isolated participants; the formal participant and framework are not changed."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
base=ROOT/'basketball_candidates/gate_buffered'
for variant in ['reid_v1','camera_v1','player_v1','player_reid_v1']:
    target=ROOT/'basketball_candidates'/variant
    target.mkdir(exist_ok=True)
    for p in base.glob('*.py'):shutil.copy2(p,target/p.name)
    source=(target/'solution.py').read_text(encoding='utf-8')
    if 'reid' in variant:
        for n in ['reid_tracker.py','reid_encoder.py']:shutil.copy2(ROOT/n,target/n)
        source=source.replace('from .tracker import IoUTracker','from .tracker import IoUTracker\nfrom .reid_tracker import AppearanceTracker\nfrom .reid_encoder import Encoder\nimport json')
        source=source.replace('self.tracker = IoUTracker()',"self.tracker = AppearanceTracker(self._reid_threshold)")
        source=source.replace('self.det.detect(np.zeros((720, 1280, 3), np.uint8))',
            "self.det.detect(np.zeros((720, 1280, 3), np.uint8))\n        root = Path(__file__).resolve().parent\n        self._reid_threshold = float(json.loads((root / 'configs' / 'reid.json').read_text())['threshold'])\n        self.encoder = Encoder(root / 'weights' / 'reid_v1.onnx')\n        self._appearance_i = 0")
        source=source.replace('self._frame_i = 0','self._frame_i = 0\n        self._appearance_i = 0')
        source=source.replace('for tid, b in self.tracker.update(dets)', 'for tid, b in self.tracker.update(dets, features)')
        source=source.replace('dets = self.det.detect(frame_rgb)',
            'dets = self.det.detect(frame_rgb)\n        features = self.encoder.encode(frame_rgb, dets) if self._appearance_i % 3 == 0 else None\n        self._appearance_i += 1')
    if variant=='camera_v1':
        shutil.copy2(ROOT/'camera_motion.py',target/'camera_motion.py')
        source=source.replace('from .tracker import IoUTracker','from .tracker import IoUTracker\nfrom .camera_motion import CameraMotion')
        source=source.replace('self.tracker = IoUTracker()','self.tracker = IoUTracker()\n        self.motion = CameraMotion()')
        source=source.replace('return []            # 非比赛帧：输出空，冻结跟踪状态保住 id',
            'self.motion.reset()\n            return []')
        source=source.replace('dets = self.det.detect(frame_rgb)',
            'dets = self.det.detect(frame_rgb)\n        transform = self.motion.update(frame_rgb, dets)\n        self.motion.apply(self.tracker, transform)')
    (target/'solution.py').write_text(source,encoding='utf-8')
print('ISOLATED_CANDIDATES_READY')
