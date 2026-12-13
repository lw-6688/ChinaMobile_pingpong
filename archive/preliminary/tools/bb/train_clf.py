#!/usr/bin/env python3
"""画面类型分类器（比赛 vs 回放/特写）训练 + 导出 ONNX。

数据：tools/bb/clf_data（本地抽帧，label=1 有球员框=比赛画面）。
验证：在 basketball/public_data 的 switch 视频上对比 GT 空帧段。

用法:
    python3 train_clf.py --data /participant/tools/bb/clf_data \
        --out /participant/tools/bb/clf.onnx --epochs 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

W, H = 224, 126
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ClfDataset(Dataset):
    def __init__(self, items, root, aug=False):
        self.items = items
        self.root = Path(root)
        self.aug = aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.imread(str(self.root / "frames" / it["file"]))
        if img is None:
            img = np.zeros((H, W, 3), np.uint8)
        if self.aug:
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.85, 1.15),
                          0, 255).astype(np.uint8)
        x = img[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        return x, int(it["label"])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        f = self.features(x)
        f = f.mean(dim=(2, 3))
        return self.head(f)


class Export(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), dim=1)


def load_items(data_root):
    labels = json.loads((Path(data_root) / "labels.json").read_text(encoding="utf-8"))
    return labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/participant/tools/bb/clf_data")
    ap.add_argument("--out", default="/participant/tools/bb/clf.onnx")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = load_items(a.data)

    # 按视频划分（前 8 个视频做验证，避免同源泄漏）
    vids = []
    for it in items:
        if it["video_id"] not in vids:
            vids.append(it["video_id"])
    val_vids = set(vids[-8:])
    tr = [it for it in items if it["video_id"] not in val_vids]
    va = [it for it in items if it["video_id"] in val_vids]
    print(f"device={device} train={len(tr)} val={len(va)} "
          f"(neg tr={sum(1-it['label'] for it in tr)} "
          f"val={sum(1-it['label'] for it in va)})", flush=True)

    trl = DataLoader(ClfDataset(tr, a.data, True), batch_size=a.batch, shuffle=True,
                     num_workers=a.workers, drop_last=True)
    val = DataLoader(ClfDataset(va, a.data, False), batch_size=a.batch, shuffle=False,
                     num_workers=max(2, a.workers // 2))

    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        run, nb, correct, tot = 0.0, 0, 0, 0
        for xb, yb in trl:
            x = xb.to(device); y = yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y)
            loss.backward(); opt.step()
            run += float(loss); nb += 1
            correct += int((out.argmax(1) == y).sum()); tot += y.numel()
        model.eval()
        vc, vt, vloss = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in val:
                x = xb.to(device); y = yb.to(device)
                out = model(x)
                vloss += float(crit(out, y))
                vc += int((out.argmax(1) == y).sum()); vt += y.numel()
        print(f"epoch {ep} train_loss={run/max(nb,1):.4f} acc={correct/max(tot,1):.4f} "
              f"| val_loss={vloss/max(len(val),1):.4f} val_acc={vc/max(vt,1):.4f} "
              f"| {time.time()-t0:.0f}s", flush=True)

    model.eval().to(device)
    dummy = torch.zeros(1, 3, H, W, device=device)
    torch.onnx.export(Export(model), dummy, a.out, opset_version=13,
                      input_names=["input"], output_names=["prob"],
                      dynamic_axes=None, do_constant_folding=True)
    print("saved", a.out)

    # —— 在 public switch 视频上验证（GT 空帧段 167..582）——
    import av
    pub = Path("/participant/basketball/public_data")
    man = json.loads((pub / "manifest.json").read_text(encoding="utf-8"))
    switch = [v for v in man["videos"] if v["cam"] == "switch"][0]
    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    preds = []
    with av.open(str(pub / switch["path"])) as cont:
        for fr in cont.decode(cont.streams.video[0]):
            img = cv2.resize(fr.to_ndarray(format="rgb24"), (W, H))
            x = img.astype(np.float32) / 255.0
            x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
            p = sess.run(None, {iname: x})[0][0]
            preds.append(int(p[1] > 0.5))     # 1 = 非比赛
    n = len(preds)
    seg_game1 = preds[:167]
    seg_ng = preds[167:583]
    seg_game2 = preds[583:n]
    def frac(v):
        return round(sum(v) / max(len(v), 1), 3)
    print(f"public switch 验证: game1(0-166) 非比赛占比={frac(seg_game1)} "
          f"| replay(167-582)={frac(seg_ng)} | game2(583-{n-1})={frac(seg_game2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
