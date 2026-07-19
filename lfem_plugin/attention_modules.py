"""
对比实验用的注意力模块包装器: SE, CBAM, ECA, EMA

接口约定:
    - __init__(in_channels: int, ...)
    - forward(x: Tensor) -> Tensor            (保持 shape 不变)
    - get_last_aux() -> dict | None           (与 LFEM 训练器兼容)
每个模块都是轻量级设计, 直接插入 backbone 层后使用.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import ChannelAttention as _UltralyticsSE
from ultralytics.nn.modules import CBAM as _UltralyticsCBAM


# ===================== SE (Squeeze-and-Excitation) =====================

class SEModule(nn.Module):
    """SE 注意力包装器 — 使用 ultralytics 内置 ChannelAttention."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.in_channels = in_channels
        reduced = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, reduced, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(reduced, in_channels, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self._last_aux = None

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1)
        y = self.act(self.conv1(y))
        y = self.sigmoid(self.conv2(y))
        out = x * y
        self._last_aux = {"scale_mean": y.mean().detach().item()}
        return out

    def get_last_aux(self):
        return self._last_aux


# ===================== CBAM =====================

class CBAMModule(nn.Module):
    """CBAM 注意力包装器 — 使用 ultralytics 内置 CBAM."""

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.in_channels = in_channels
        reduced = max(8, in_channels // reduction)
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self._last_aux = None

    def forward(self, x):
        ca = self.channel_att(x)
        x_ca = x * ca
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([max_out, avg_out], dim=1))
        out = x_ca * sa
        self._last_aux = {"ca_mean": ca.mean().detach().item(), "sa_mean": sa.mean().detach().item()}
        return out

    def get_last_aux(self):
        return self._last_aux


# ===================== ECA (Efficient Channel Attention) =====================

class ECAModule(nn.Module):
    """
    ECA (Efficient Channel Attention) 模块.

    参考: "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks" (CVPR 2020)
    特点: 全局平均池化 + 自适应一维卷积, 轻量, 无需降维.
    """

    def __init__(self, in_channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        self.in_channels = in_channels
        k = int(abs(math.log2(in_channels) / gamma + b / gamma))
        k = k if k % 2 else k + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self._last_aux = None

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        out = x * y
        self._last_aux = {"scale_mean": y.mean().detach().item()}
        return out

    def get_last_aux(self):
        return self._last_aux


# ===================== EMA (Efficient Multi-Scale Attention) =====================

class EMMAModule(nn.Module):
    """
    EMA (Efficient Multi-Scale Attention) 模块.

    参考: "EMA: Efficient Multi-Scale Attention Module" (CVPR 2023)
    特点: 分组并行多尺度 + 跨空间注意力交互, 轻量高效.
    """

    def __init__(self, in_channels: int, groups: int = None):
        super().__init__()
        self.in_channels = in_channels
        self.groups = groups or max(4, in_channels // 16)

        assert in_channels % self.groups == 0, f"in_channels({in_channels}) must be divisible by groups({self.groups})"

        self.group_conv3x3 = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=1,
            groups=self.groups, bias=False,
        )
        self.group_conv3x3_d2 = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, padding=2,
            dilation=2, groups=self.groups, bias=False,
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv1_1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)

        self.cross_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

        self._last_aux = None

    def forward(self, x):
        B, C, H, W = x.shape

        x1 = self.group_conv3x3(x)
        x2 = self.group_conv3x3_d2(x)

        x_gap = self.gap(x)
        x_gap = self.conv1_1(x_gap)
        weights = self.sigmoid(x_gap)

        x1_w = x1 * weights
        x2_w = x2 * weights

        cat = torch.cat([x1_w, x2_w], dim=1)
        gate = self.sigmoid(self.cross_conv(cat))
        out = x + x * gate

        self._last_aux = {"gate_mean": gate.mean().detach().item()}
        return out

    def get_last_aux(self):
        return self._last_aux
