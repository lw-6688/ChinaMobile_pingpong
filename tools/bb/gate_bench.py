"""CPU-only：在 public 篮球视频上评估分类器门控策略（阈值/迟滞/步长）。

输出：不同组合下，比赛段误伤率 与 回放段抑制率。
"""
import json
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

W, H = 224, 126
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
PUB = Path("/participant/basketball/public_data")

sess = ort.InferenceSession("/participant/tools/bb/clf.onnx",
                            providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name


def probs(video_rel):
    out = []
    with av.open(str(PUB / video_rel)) as cont:
        for fr in cont.decode(cont.streams.video[0]):
            img = cv2.resize(fr.to_ndarray(format="rgb24"), (W, H))
            x = img.astype(np.float32) / 255.0
            x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
            p = sess.run(None, {iname: np.ascontiguousarray(x)})[0][0]
            out.append(float(p[0]))     # P(非比赛)
    return out


def simulate(ng, th, hyst, stride):
    state = False
    ngc = gmc = 0
    pred = []
    for i, p in enumerate(ng):
        if i % stride == 0:
            if p > th:
                ngc += 1; gmc = 0
            else:
                gmc += 1; ngc = 0
            if state and gmc >= hyst:
                state = False
            elif not state and ngc >= hyst:
                state = True
        pred.append(state)
    return pred


man = json.loads((PUB / "manifest.json").read_text(encoding="utf-8"))
switch = [v for v in man["videos"] if v["cam"] == "switch"][0]
main = [v for v in man["videos"] if v["cam"] == "main"][0]

p_sw = probs(switch["path"])
p_ma = probs(main["path"])
print(f"switch frames={len(p_sw)} main frames={len(p_ma)}")
print(f"switch P(ng): replay[167:583] mean={np.mean(p_sw[167:583]):.3f} "
      f"game1 mean={np.mean(p_sw[:167]):.3f} game2 mean={np.mean(p_sw[583:]):.3f}")
print(f"main  P(ng): mean={np.mean(p_ma):.3f} max={np.max(p_ma):.3f}")

print("\n thr hyst stride | main误伤 game1误伤 replay抑制 game2误伤")
for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    for hyst in (1, 2, 3):
        for stride in (1, 5):
            pm = simulate(p_ma, th, hyst, stride)
            ps = simulate(p_sw, th, hyst, stride)
            main_fp = np.mean(pm)
            g1 = np.mean(ps[:167])
            rp = np.mean(ps[167:583])
            g2 = np.mean(ps[583:])
            print(f" {th:.1f}  {hyst}    {stride}   |  {main_fp:.3f}   {g1:.3f}    "
                  f"{rp:.3f}     {g2:.3f}")
