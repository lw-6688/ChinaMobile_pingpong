#!/usr/bin/env python3
"""乒乓球热图检测器模型：轻量 U-Net，输出单通道 logit 热图。

输入 (N, 9, H, W)，输出 (N, 1, H, W) logit（训练用）；导出 ONNX 时接 Sigmoid。
H/W 需能被 8 整除。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn(ci: int, co: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, 3, padding=1, bias=False),
        nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False),
        nn.BatchNorm2d(co), nn.ReLU(inplace=True),
    )


class BallUNet(nn.Module):
    def __init__(self, in_ch: int = 9, base: int = 32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.e1 = _conv_bn(in_ch, base)
        self.e2 = _conv_bn(base, base * 2)
        self.e3 = _conv_bn(base * 2, base * 4)
        self.e4 = _conv_bn(base * 4, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.d3 = _conv_bn(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d2 = _conv_bn(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d1 = _conv_bn(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -2.0)   # 初始 pred≈0.12，稳定 focal loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(e4), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)


class _Export(nn.Module):
    """导出用：logit -> sigmoid(概率热图)，与参赛者 BallDetector 约定一致。"""

    def __init__(self, model: BallUNet):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))
