#!/usr/bin/env python3
"""乒乓球球检测器训练 + 导出 ONNX（多进程数据加载版）。

用法（平台实例上）:
    python3 pp_index.py --data /root/pp_train_data --out train_index.jsonl
    python3 pp_train.py --data /root/pp_train_data --index train_index.jsonl \
        --out ball_new.onnx --epochs 12 --batch 16 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from pp_dataset import load_index, make_sample, read_ball_centers
from pp_model import BallUNet, _Export

cv2.setNumThreads(1)   # 避免 worker 内 cv2 线程争用


class ListSampler(Sampler):
    """按给定索引顺序采样（用于可复现的 per-epoch 洗牌 + 断点跳过）。"""

    def __init__(self, order):
        self.order = list(order)

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


def focal_loss(logit: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (gt >= 0.9).float()
    neg = 1.0 - pos
    npos = pos.sum().clamp(min=1.0)
    pos_loss = (-((1 - pred) ** 2) * torch.log(pred) * pos).sum()
    neg_loss = (-((1 - gt) ** 4) * (pred ** 2) * torch.log(1 - pred) * neg).sum()
    return (pos_loss + neg_loss) / npos


class PPDataset(Dataset):
    """map-style：随机访问 (clip, frame)，worker 内缓存 VideoCapture。"""

    def __init__(self, clips, data_root: Path, H, W, sigma, aug, stride=1):
        self.clips = clips
        self.root = Path(data_root)
        self.H, self.W, self.sigma, self.aug = H, W, sigma, aug
        self.samples = []
        for ci, c in enumerate(clips):
            for f in range(2, int(c["n_frames"]), max(1, stride)):
                self.samples.append((ci, f))
        self._caps: dict[int, cv2.VideoCapture] = {}
        self._ann: dict[int, dict] = {}
        self._rng = random.Random()

    def __len__(self) -> int:
        return len(self.samples)

    def _cap(self, ci: int) -> cv2.VideoCapture:
        if ci in self._caps:
            return self._caps[ci]
        if len(self._caps) >= 6:                       # LRU 限句柄数
            k = next(iter(self._caps))
            self._caps.pop(k).release()
        cap = cv2.VideoCapture(str(self.root / self.clips[ci]["video"]))
        self._caps[ci] = cap
        return cap

    def _centers(self, ci: int) -> dict:
        if ci not in self._ann:
            self._ann[ci] = read_ball_centers(self.root / self.clips[ci]["ann"])
        return self._ann[ci]

    def __getitem__(self, i: int):
        ci, f = self.samples[i]
        clip = self.clips[ci]
        cap = self._cap(ci)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 2)
        frames = []
        for _ in range(3):
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((clip["H"], clip["W"], 3), np.uint8)
            frames.append(fr)
        ann = self._centers(ci)
        centers = [ann.get(f - 2 + k) for k in range(3)]
        return make_sample(frames, centers, self.H, self.W, self.sigma,
                           self._rng, self.aug)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    hit, tot_ball, fp, tot_noball = 0, 0, 0, 0
    for xb, yb in loader:
        x = xb.to(device, non_blocking=True)
        y = yb.to(device, non_blocking=True)
        logit = model(x)
        tot += float(focal_loss(logit, y)); n += 1
        prob = torch.sigmoid(logit)[:, 0]
        b = prob.shape[0]
        flat = prob.reshape(b, -1)
        peak, idx = flat.max(1)
        py = (idx // prob.shape[2]).float()
        px = (idx % prob.shape[2]).float()
        yn = yb.numpy()
        for i in range(b):
            has = bool((yn[i] > 0.5).any())
            if has:
                tot_ball += 1
                ys, xs = np.nonzero(yn[i, 0] > 0.5)
                gy, gx = ys.mean(), xs.mean()
                if peak[i] > 0.3 and float(((px[i] - gx) ** 2 + (py[i] - gy) ** 2) ** 0.5) <= 8:
                    hit += 1
            else:
                tot_noball += 1
                if peak[i] > 0.3:
                    fp += 1
    model.train()
    return {"val_loss": round(tot / max(n, 1), 5),
            "ball_recall@8px": round(hit / max(tot_ball, 1), 4),
            "fp_rate": round(fp / max(tot_noball, 1), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="乒乓球检测器训练")
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default="ball_new.onnx")
    ap.add_argument("--ckpt-dir", default="ckpt_ball")
    ap.add_argument("--H", type=int, default=432)
    ap.add_argument("--W", type=int, default=768)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="从 ckpt/last.pt 续训")
    ap.add_argument("--save-every", type=int, default=200, help="每 N 步存一次断点")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    assert a.H % 8 == 0 and a.W % 8 == 0, "H/W 必须能被 8 整除"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    data_root = Path(a.data)
    clips = load_index(a.index)
    random.Random(a.seed).shuffle(clips)

    if a.smoke:
        clips = clips[:6]
        a.epochs = 1
        val_clips, train_clips = clips[:2], clips[:]
    else:
        nval = max(1, int(len(clips) * a.val_ratio))
        val_clips, train_clips = clips[:nval], clips[nval:]
    print(f"device={device} train={len(train_clips)} val={len(val_clips)} "
          f"in={a.H}x{a.W} base={a.base} workers={a.workers}", flush=True)

    ds = PPDataset(train_clips, data_root, a.H, a.W, a.sigma, True, a.stride)
    batches_per_epoch = len(ds) // a.batch
    print(f"train samples/epoch = {len(ds)}  batches = {batches_per_epoch}", flush=True)
    if a.smoke:
        vds = PPDataset(val_clips, data_root, a.H, a.W, a.sigma, False, 4)
    else:
        vds = PPDataset(val_clips, data_root, a.H, a.W, a.sigma, False, 2)
    vdl = DataLoader(vds, batch_size=a.batch, shuffle=False,
                     num_workers=max(2, a.workers // 2), pin_memory=True)

    model = BallUNet(in_ch=9, base=a.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    ckpt_dir = Path(a.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    logf = (ckpt_dir / "log.jsonl").open("a" if a.resume else "w", encoding="utf-8")
    best = -1.0
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    start_epoch, start_step = 0, 0
    if a.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = int(ck["epoch"])
        start_step = int(ck.get("step", 0))
        best = float(ck.get("best", -1.0))
        print(f"resume from epoch {start_epoch} step {start_step}", flush=True)

    for epoch in range(start_epoch, a.epochs):
        model.train()
        base = start_step if epoch == start_epoch else 0
        order = list(range(len(ds)))
        random.Random(a.seed * 1000 + epoch).shuffle(order)
        order = order[base * a.batch:]          # 断点续训：直接丢弃已训样本
        sampler = ListSampler(order)
        dl = DataLoader(ds, batch_size=a.batch, sampler=sampler,
                        num_workers=a.workers, pin_memory=True, drop_last=False)
        t0 = time.time()
        run, nb = 0.0, 0
        for bi, (xb, yb) in enumerate(dl):
            step = base + bi + 1
            x = xb.to(device, non_blocking=True)
            y = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                loss = focal_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += float(loss); nb += 1
            if nb % 100 == 0:
                print(f"  epoch {epoch} step {step}/{batches_per_epoch} loss {run/nb:.3f} "
                      f"{(time.time()-t0)/nb:.3f}s/step", flush=True)
            if step % a.save_every == 0 and not a.smoke:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "epoch": epoch,
                            "step": step, "best": best}, last_path)
            if a.smoke and nb >= 20:
                break
        sched.step()
        msg = {"epoch": epoch, "steps": nb,
               "train_loss": round(run / max(nb, 1), 5), "sec": round(time.time() - t0, 1)}
        if not a.smoke:
            msg.update(evaluate(model, vdl, device))
        print("[epoch]", json.dumps(msg, ensure_ascii=False), flush=True)
        logf.write(json.dumps(msg, ensure_ascii=False) + "\n"); logf.flush()
        score = msg.get("ball_recall@8px", 0.0) - msg.get("fp_rate", 0.0)
        if score >= best or a.smoke:
            best = max(best, score)
            torch.save({"model": model.state_dict(), "args": vars(a)}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch + 1,
                    "step": 0, "best": best}, last_path)

    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    model.eval().to(device)
    export = _Export(model).eval()
    dummy = torch.zeros(1, 9, a.H, a.W, device=device)
    torch.onnx.export(export, dummy, a.out, opset_version=13,
                      input_names=["input"], output_names=["heatmap"],
                      dynamic_axes=None, do_constant_folding=True)
    logf.close()
    print(f"完成：{a.out}（H={a.H} W={a.W} sigma={a.sigma}）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
