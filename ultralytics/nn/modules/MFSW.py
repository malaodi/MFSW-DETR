import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock
from .wtconv2d import WTConv2d

__all__ = ("CSP_MFSW")

# ================= CBS Block =================
class ConvBlock(nn.Module):
    """Conv + BN + SiLU"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# ================= Fig 3(a): FPU (Frequency Processing Unit) =================
class LearnableSpectralFilter(nn.Module):
    def __init__(self, channels, h, w):
        super().__init__()
        self.freq_h = h
        self.freq_w = w // 2 + 1

        mask = torch.ones((1, channels, self.freq_h, self.freq_w))

        rh = int(self.freq_h * 0.1)
        cw = int(self.freq_w * 0.1)
        mask[:, :, :rh, :cw] = 0

        self.weight = nn.Parameter(mask, requires_grad=True)

    def forward(self, x_freq):
        return x_freq * torch.sigmoid(self.weight)


class FPU(nn.Module):
    def __init__(self, c, h=640, w=640):
        super().__init__()
        self.pre_conv = ConvBlock(c, c, k=3)
        self.learnable_high_pass = LearnableSpectralFilter(c, h, w)
        self.mid_conv = ConvBlock(c, c, k=3)

    def forward(self, x):
        batch, c, h, w = x.shape
        x = self.pre_conv(x)
        x_freq = torch.fft.rfft2(x, norm='ortho')
        x_freq_filtered = self.learnable_high_pass(x_freq)
        real = self.mid_conv(x_freq_filtered.real)
        imag = x_freq_filtered.imag

        y_f = torch.fft.irfft2(torch.complex(real, imag), s=(h, w), norm='ortho')

        return y_f


# ================= Fig 3(b): SPU (Spatial Processing Unit) =================
class SPU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pre_conv = ConvBlock(c, c, k=3)

        # Scharr
        sx = torch.tensor([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=torch.float32)
        sy = torch.tensor([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=torch.float32)
        self.register_buffer('kx', sx.view(1, 1, 3, 3).repeat(c, 1, 1, 1))
        self.register_buffer('ky', sy.view(1, 1, 3, 3).repeat(c, 1, 1, 1))

        self.mid_conv = ConvBlock(c * 2, c, k=3)
        self.post_conv = nn.Conv2d(c, c, kernel_size=1)

    def forward(self, x):
        x_in = self.pre_conv(x)
        grad_x = F.conv2d(x_in, self.kx, padding=1, groups=x.shape[1])
        grad_y = F.conv2d(x_in, self.ky, padding=1, groups=x.shape[1])
        feat = self.mid_conv(torch.cat([grad_x, grad_y], dim=1))
        feat = feat + x_in
        return self.post_conv(feat)


# ================= Fig 3(c): WPU (Wavelet Processing Unit) =================
class WPU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.wavelet_engine = WTConv2d(c, c, kernel_size=5, wt_levels=1, wt_type='db1')

    def forward(self, x):
        return self.wavelet_engine(x)


# ================= Fig 2: Select (Feature Selection & Fusion) =================
class Select(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(c * 3, c // 2),
            nn.ReLU(inplace=True),
            nn.Linear(c // 2, c * 3),
            nn.Sigmoid()
        )
        self.final_conv = nn.Conv2d(c * 3, c, kernel_size=1)

    def forward(self, ys, yf, yw):
        b, c, _, _ = ys.shape
        # 1. GAP
        s_g = self.gap(ys).view(b, -1)
        f_g = self.gap(yf).view(b, -1)
        w_g = self.gap(yw).view(b, -1)

        # 2. MLP
        weights = self.mlp(torch.cat([s_g, f_g, w_g], dim=1)).view(b, 3, c, 1, 1)

        # 3. ⊙ Element-wise multiplication
        ys = ys * weights[:, 0]
        yf = yf * weights[:, 1]
        yw = yw * weights[:, 2]

        # 4. Concat & 1x1 Conv
        return self.final_conv(torch.cat([ys, yf, yw], dim=1))


# ================= Fig 2 Overall: MFSW Module =================
class MFSW(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        # 1. Shunt Stage:
        self.pwc_f = nn.Conv2d(c1, c2, 1)
        self.pwc_s = nn.Conv2d(c1, c2, 1)
        self.pwc_w = nn.Conv2d(c1, c2, 1)

        # 2. Perceive Stage: FPU, SPU, WPU
        self.fpu = FPU(c2)
        self.spu = SPU(c2)
        self.wpu = WPU(c2)

        # 3. Select Stage:
        self.select = Select(c2)

    def forward(self, x):
        # Shunt
        xf, xs, xw = self.pwc_f(x), self.pwc_s(x), self.pwc_w(x)
        # Perceive
        yf, ys, yw = self.fpu(xf), self.spu(xs), self.wpu(xw)
        # Select
        return self.select(ys, yf, yw)


# ================= CSP_MFSW =================
class CSP_MFSW(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvBlock(c1, c2, 1, 1)
        self.cv2 = ConvBlock((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(MFSW(self.c, self.c) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))