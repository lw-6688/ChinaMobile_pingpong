"""参赛者篮球方案 v2（替换 basketball/participant/solution.py）。

改进：
  1) 跟踪器换成 Kalman + 两段关联（见 tracker.py）
  2) 画面类型分类器门控：回放/特写等非比赛帧直接输出空，避免大片 FP；
     非比赛帧冻结跟踪状态（不更新、不老化），保住 id 连续性。
  3) 分类器带迟滞（连续 2 帧才切换状态），抗单帧误判。

模型：weights/player.onnx（检测，赛事方提供）+ tools/bb/clf.onnx（分类器，自训）。
"""

from __future__ import annotations

import cv2
import numpy as np

from core.types import RunContext, Track, VideoMeta

from .base_solution import BaseSolution
from .player_detector import IN_H, IN_W, PlayerDetector, weights_path
from .tracker import IoUTracker
from .reid_tracker import AppearanceTracker
from .reid_encoder import Encoder
import json
from .runtime import BufferedTrtInfer, buffered_detector

CLASSES = [0]
from pathlib import Path
CLF_PATH = str(Path(__file__).resolve().parent / "weights" / "clf.onnx")
CLF_W, CLF_H = 224, 126
CLF_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
CLF_STD = np.array([0.229, 0.224, 0.225], np.float32)
NG_TH = 0.5          # 非比赛概率阈值（1 - P(game)）
HYST = 2             # 连续多少帧才切换 比赛/非比赛 状态
CLF_STRIDE = 5       # 每 K 帧才真正跑一次分类器（回放段很长，抽样足够）


class Solution(BaseSolution):
    def prepare(self, context: RunContext) -> None:
        onnx_path = weights_path()

        model, backend = None, None
        buffered = None
        try:
            from core.trt import load_or_build
            from pathlib import Path
            trt_cache = Path(context.output_dir) / "trt_cache"
            input_name, shape = self._onnx_input_meta(onnx_path)
            model, how = load_or_build(
                onnx_path, trt_cache, input_name=input_name, shape=shape, log=print)
            backend = f"tensorrt_{how}"
            buffered = BufferedTrtInfer(model)
            infer = buffered
        except Exception as e:  # noqa: BLE001
            print(f"[bb] TRT 不可用（{type(e).__name__}: {e}），回退 onnxruntime")
            import onnxruntime as ort
            sess = ort.InferenceSession(
                str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            iname = sess.get_inputs()[0].name
            infer = lambda x: sess.run(None, {iname: x})[0]
            backend = "onnxruntime"

        DetectorClass = buffered_detector(PlayerDetector)
        self.det = DetectorClass(infer, input_size=(IN_H, IN_W), classes=CLASSES,
                                 layout="e2e", input_buffer=buffered.input_array if buffered else None)
        self.det.detect(np.zeros((720, 1280, 3), np.uint8))
        root = Path(__file__).resolve().parent
        self._reid_threshold = float(json.loads((root / 'configs' / 'reid.json').read_text())['threshold'])
        self.encoder = Encoder(root / 'weights' / 'reid_v1.onnx')
        self._appearance_i = 0
        self.tracker = AppearanceTracker(self._reid_threshold)

        self._clf = None
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            self._clf = ort.InferenceSession(CLF_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
            self._clf_in = self._clf.get_inputs()[0].name
        except Exception as e:  # noqa: BLE001
            print(f"[bb] 分类器不可用（{e}），不做非比赛帧过滤")

        context.info["backend"] = backend
        context.info["classifier"] = bool(self._clf)

    @staticmethod
    def _onnx_input_meta(onnx_path) -> tuple[str, tuple[int, ...]]:
        import onnx
        m = onnx.load(str(onnx_path))
        inp = m.graph.input[0]
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            v = d.dim_value if d.dim_value > 0 else -1
            dims.append(v)
        dims = [1 if d == -1 and i == 0 else
                (IN_H if d == -1 and i == 2 else (IN_W if d == -1 and i == 3 else d))
                for i, d in enumerate(dims)]
        return inp.name, tuple(dims)

    def reset(self, video_meta: VideoMeta) -> None:
        self.tracker = AppearanceTracker(self._reid_threshold)
        self._non_game = False
        self._ng_cnt = 0
        self._gm_cnt = 0
        self._frame_i = 0
        self._appearance_i = 0

    def _is_non_game(self, frame_rgb: np.ndarray) -> bool:
        if self._clf is None:
            return False
        if (self._frame_i % CLF_STRIDE) != 0:      # 抽帧：复用上次状态
            self._frame_i += 1
            return self._non_game
        self._frame_i += 1
        img = cv2.resize(frame_rgb, (CLF_W, CLF_H))
        x = img.astype(np.float32) / 255.0
        x = ((x - CLF_MEAN) / CLF_STD).transpose(2, 0, 1)[None]
        prob = self._clf.run(None, {self._clf_in: np.ascontiguousarray(x)})[0][0]
        ng = float(prob[0])          # 类别 0 = 非比赛（label=0 无球员框）
        vote = ng > NG_TH
        if vote:
            self._ng_cnt += 1; self._gm_cnt = 0
        else:
            self._gm_cnt += 1; self._ng_cnt = 0
        if self._non_game and self._gm_cnt >= HYST:
            self._non_game = False
        elif not self._non_game and self._ng_cnt >= HYST:
            self._non_game = True
        return self._non_game

    def process_frame(self, frame_rgb, frame_meta) -> list[Track]:
        if self._is_non_game(frame_rgb):
            return []            # 非比赛帧：输出空，冻结跟踪状态保住 id
        fid = frame_meta["frame_id"]
        dets = self.det.detect(frame_rgb)
        features = self.encoder.encode(frame_rgb, dets) if self._appearance_i % 3 == 0 else None
        self._appearance_i += 1
        return [Track(frame_id=fid, track_id=tid,
                      bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                for tid, b in self.tracker.update(dets, features)]

    def finish_video(self, video_meta: VideoMeta) -> list[Track]:
        return []
