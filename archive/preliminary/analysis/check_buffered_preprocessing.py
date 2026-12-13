"""Check exact preprocessing values across frame sizes and reused buffers."""
from pathlib import Path
import importlib.util
import numpy as np

root = Path(__file__).resolve().parent / 'basketball_candidates'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

det = load('original_detector', root / 'reference/player_detector.py')
runtime = load('buffered_runtime', root / 'runtime.py')
a = det.PlayerDetector(None)
b = runtime.buffered_detector(det.PlayerDetector)(None)
rng = np.random.default_rng(42)
for h, w in [(720, 1280), (1080, 1920), (1280, 720), (512, 512), (1080, 1920), (1080, 1920)]:
    frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    x, p = a._letterbox(frame)
    y, q = b._letterbox(frame)
    assert np.array_equal(x, y), (h, w, np.max(np.abs(x - y)))
    assert p == q and y.flags.c_contiguous
print('EXACT_PREPROCESSING_EQUIVALENCE_AND_BUFFER_REUSE_PASSED')
