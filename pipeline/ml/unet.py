"""Small 2D U-Net for storm-core segmentation (Phase 1B).

Spec: 2 input channels (REF, VEL) -> 1 output channel (storm-core mask);
base filters 16; kept small for CPU training and DML inference.

Architecture (all convs 3x3, same-padding, BN+ReLU; no dropout):
  enc1: 2  -> 16 (full res)   pool -> /2
  enc2: 16 -> 16   pool -> /4
  enc3: 16 -> 32   pool -> /8
  enc4: 32 -> 32   pool -> /16
  enc5: 32 -> 64   pool -> /32
  enc6: 64 -> 64 (bottleneck, /32)
  dec5: up(64->64)  + concat enc5 (64) -> 64   (/16)
  dec4: up(64->32)  + concat enc4 (32) -> 32   (/8)
  dec3: up(32->32)  + concat enc3 (32) -> 32   (/4)
  dec2: up(32->16)  + concat enc2 (16) -> 16   (/2)
  dec1: up(16->16)  + concat enc1 (16) -> 16   (full res)
  head: 1x1 conv 16 -> 1 (logit, full res)

Input must be divisible by 32 (6 pooling stages: 2^5=32; training crops are
256x256; full 461x461 grids are zero-padded to 480x480 at inference).

~0.39 M parameters — small by design (spec: "keep the initial model small").
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, inc, outc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(inc, outc, 3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
            nn.Conv2d(outc, outc, 3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, in_ch=2, base=16):
        super().__init__()
        c = base  # 16
        self.enc1 = DoubleConv(in_ch, c)
        self.enc2 = DoubleConv(c, c)
        self.enc3 = DoubleConv(c, 2 * c)
        self.enc4 = DoubleConv(2 * c, 2 * c)
        self.enc5 = DoubleConv(2 * c, 4 * c)
        self.enc6 = DoubleConv(4 * c, 4 * c)
        self.pool = nn.MaxPool2d(2)
        self.up5 = nn.ConvTranspose2d(4 * c, 4 * c, 2, stride=2)
        self.dec5 = DoubleConv(4 * c + 4 * c, 4 * c)
        self.up4 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec4 = DoubleConv(2 * c + 2 * c, 2 * c)
        self.up3 = nn.ConvTranspose2d(2 * c, 2 * c, 2, stride=2)
        self.dec3 = DoubleConv(2 * c + 2 * c, 2 * c)
        self.up2 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec2 = DoubleConv(c + c, c)
        self.up1 = nn.ConvTranspose2d(c, c, 2, stride=2)
        self.dec1 = DoubleConv(c + c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))
        e6 = self.enc6(self.pool(e5))
        d = self.dec5(torch.cat([self.up5(e6), e5], dim=1))
        d = self.dec4(torch.cat([self.up4(d), e4], dim=1))
        d = self.dec3(torch.cat([self.up3(d), e3], dim=1))
        d = self.dec2(torch.cat([self.up2(d), e2], dim=1))
        d = self.dec1(torch.cat([self.up1(d), e1], dim=1))
        return self.head(d)  # logit, same spatial size as input


def count_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    m = SmallUNet()
    x = torch.randn(1, 2, 256, 256)
    y = m(x)
    print(f"params: {count_params(m):,}  in {tuple(x.shape)} -> out {tuple(y.shape)}")
    x2 = torch.randn(1, 2, 480, 480)
    print(f"480x480 ok -> {tuple(m(x2).shape)}")