"""
LFEM v6.8-WeakDynamic Simplified: v6.7 简化版

[修改] 精简 Gain Predictor 的 condition 输入
    v6.7: condition = GAP_proj(8D) + local_std(2D) + freq_energy(2D) + contrast(1D) = 13D
    v6.8: condition = GAP_proj(8D) + contrast(1D) = 9D

    删除: local_std_summary (跨图像变化极小), freq_energy (几乎恒定)
    保留: gap_proj (v6 基础特征), contrast (信息量大, 跨图像变化显著)

[保留] v6 已验证有效的设计
    ✅ ECA attention
    ✅ Block DCT 8x8
    ✅ 浅层 MLP: Linear(9 → 8 → 3) → Sigmoid
    ✅ 全局 beta (nn.Parameter)
    ✅ 三频带设计 (固定边界)
    ✅ 高频窄范围 [0.94, 0.98]

[频带设计] 固定边界，与 v6 一致
    low:   归一化频率 [0, 0.30)
    mid:   [0.30, 0.65)
    high:  [0.65, 1.0]
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules import GhostConv


class LFEM_v6_8_WeakDynamic(nn.Module):

    def __init__(
        self,
        in_channels: int,
        block_size: int = 8,
        reduce_ratio: int = 4,
        min_reduced_channels: int = 8,
        low_radius: float = 0.30,
        mid_radius: float = 0.65,
        eca_gamma: int = 2,
        eca_b: int = 1,
        low_mult_min: float = 0.85,
        low_mult_max: float = 1.15,
        mid_mult_min: float = 0.90,
        mid_mult_max: float = 1.10,
        high_mult_min: float = 0.94,
        high_mult_max: float = 0.98,
        beta_max: float = 0.4,
        beta_init: float = 0.2,
        cond_gap_dim: int = 8,
        hidden_dim: int = 8,
        use_ghost_conv: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.block_size = block_size
        self.low_radius = low_radius
        self.mid_radius = mid_radius
        self.low_mult_min = low_mult_min
        self.low_mult_max = low_mult_max
        self.mid_mult_min = mid_mult_min
        self.mid_mult_max = mid_mult_max
        self.high_mult_min = high_mult_min
        self.high_mult_max = high_mult_max
        self.beta_max = beta_max
        self.cond_gap_dim = cond_gap_dim

        self.reduced_channels = min(
            in_channels,
            max(min_reduced_channels, in_channels // max(reduce_ratio, 1)),
        )

        self.reduce_conv = nn.Sequential(
            GhostConv(in_channels, self.reduced_channels, k=1, act=False) if use_ghost_conv else nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.reduced_channels),
            nn.SiLU(inplace=True),
        )

        eca_k = int(abs(math.log2(self.reduced_channels) / eca_gamma + eca_b / eca_gamma))
        eca_k = eca_k if eca_k % 2 else eca_k + 1
        self.eca_conv = nn.Conv1d(1, 1, kernel_size=eca_k, padding=eca_k // 2, bias=False)
        self.eca_act = nn.Sigmoid()

        self.gap_proj = nn.Linear(self.reduced_channels, cond_gap_dim, bias=True)
        nn.init.normal_(self.gap_proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.gap_proj.bias)

        cond_dim = cond_gap_dim + 1

        self.gain_predictor = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3, bias=True),
            nn.Sigmoid(),
        )
        for layer in self.gain_predictor:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.gain_predictor[2].bias, mean=0.0, std=0.01)

        beta_init_clamped = min(max(beta_init, 1e-4), beta_max - 1e-4)
        self.beta_logit = nn.Parameter(
            torch.logit(torch.tensor(beta_init_clamped / beta_max, dtype=torch.float32))
        )

        self.restore_conv = (GhostConv(self.reduced_channels, in_channels, k=1, act=False) if use_ghost_conv else nn.Conv2d(self.reduced_channels, in_channels, kernel_size=1, bias=False))
        if not use_ghost_conv:
            nn.init.zeros_(self.restore_conv.weight)

        self._last_aux: dict | None = None
        self._dct_cache: dict[tuple, torch.Tensor] = {}

    def _build_dct_matrix(self, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (n, device.type, device.index if device.index is not None else -1, dtype)
        cached = self._dct_cache.get(key)
        if cached is None or cached.device != device or cached.dtype != dtype:
            idx = torch.arange(n, device=device, dtype=dtype)
            k = idx.reshape(-1, 1)
            mat = torch.cos(math.pi * k * (2 * idx + 1) / (2 * n))
            mat[0, :] *= 1.0 / math.sqrt(n)
            mat[1:, :] *= math.sqrt(2.0 / n)
            self._dct_cache[key] = mat
        return self._dct_cache[key]

    def _build_band_masks(self, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs = self.block_size
        idx = torch.arange(bs, device=reference.device, dtype=reference.dtype)
        uu = idx[:, None].expand(bs, bs)
        vv = idx[None, :].expand(bs, bs)
        radius = torch.sqrt(uu ** 2 + vv ** 2)
        radius = radius / radius.max().clamp(min=1e-8)
        low_mask = (radius <= self.low_radius).to(reference.dtype)
        mid_mask = ((radius > self.low_radius) & (radius <= self.mid_radius)).to(reference.dtype)
        high_mask = (radius > self.mid_radius).to(reference.dtype)
        return low_mask, mid_mask, high_mask

    def _split_blocks(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bs = self.block_size
        return (
            x.contiguous()
            .view(b, c, h // bs, bs, w // bs, bs)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
        )

    def _merge_blocks(self, x: torch.Tensor) -> torch.Tensor:
        b, c, hb, wb, _, _ = x.shape
        bs = self.block_size
        return (
            x.permute(0, 1, 2, 4, 3, 5)
            .contiguous()
            .view(b, c, hb * bs, wb * bs)
        )

    def _block_dct(self, blocks: torch.Tensor) -> torch.Tensor:
        c = self._build_dct_matrix(self.block_size, blocks.device, blocks.dtype)
        return torch.matmul(torch.matmul(c, blocks), c.t())

    def _block_idct(self, blocks: torch.Tensor) -> torch.Tensor:
        c = self._build_dct_matrix(self.block_size, blocks.device, blocks.dtype)
        return torch.matmul(torch.matmul(c.t(), blocks), c)

    def _eca_forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(-1, -2)
        y = self.eca_conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.eca_act(y)

    def get_last_aux(self) -> dict | None:
        return self._last_aux

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bs = self.block_size
        eps = 1e-4

        x_reduced = self.reduce_conv(x)
        x_down = F.avg_pool2d(x_reduced, kernel_size=2, stride=2)
        x_attended = self._eca_forward(x_down)

        gap = F.adaptive_avg_pool2d(x_attended, 1).view(b, -1)
        gap_feat = self.gap_proj(gap)

        hd, wd = x_attended.shape[-2], x_attended.shape[-1]
        pad_h = (bs - hd % bs) % bs
        pad_w = (bs - wd % bs) % bs
        if pad_h or pad_w:
            x_pad = F.pad(x_attended, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_pad = x_attended

        low_mask, mid_mask, high_mask = self._build_band_masks(x_pad)
        low_mask_v = low_mask.view(1, 1, 1, 1, bs, bs)
        mid_mask_v = mid_mask.view(1, 1, 1, 1, bs, bs)
        high_mask_v = high_mask.view(1, 1, 1, 1, bs, bs)

        blocks = self._split_blocks(x_pad)
        freq_blocks = self._block_dct(blocks)
        freq_abs = freq_blocks.abs() + eps

        total_energy = freq_abs.sum(dim=(4, 5))
        dc_component = freq_abs[..., 0, 0]
        ac_component = total_energy - dc_component
        contrast = (ac_component / (dc_component + eps)).mean(dim=(1, 2, 3)).view(b, 1)

        condition = torch.cat([gap_feat, contrast], dim=1)

        alpha = self.gain_predictor(condition)

        low_mult = (self.low_mult_min + alpha[:, 0] * (self.low_mult_max - self.low_mult_min)).view(-1, 1, 1, 1, 1, 1)
        mid_mult = (self.mid_mult_min + alpha[:, 1] * (self.mid_mult_max - self.mid_mult_min)).view(-1, 1, 1, 1, 1, 1)
        high_mult = (self.high_mult_min + alpha[:, 2] * (self.high_mult_max - self.high_mult_min)).view(-1, 1, 1, 1, 1, 1)

        band_mult = (
            low_mult * low_mask_v +
            mid_mult * mid_mask_v +
            high_mult * high_mask_v
        )

        enhanced_freq = freq_blocks * band_mult
        enhanced_down = self._merge_blocks(self._block_idct(enhanced_freq))
        enhanced_down = enhanced_down[..., :hd, :wd]
        enhanced_down = torch.clamp(enhanced_down, -50.0, 50.0)
        enhanced = F.interpolate(enhanced_down, size=(h, w), mode="bilinear", align_corners=False)

        residual = self.restore_conv(enhanced - x_reduced)
        beta = torch.sigmoid(self.beta_logit) * self.beta_max
        output = x + beta * residual

        self._last_aux = {
            "alpha_low": alpha[0, 0].detach(),
            "alpha_mid": alpha[0, 1].detach(),
            "alpha_high": alpha[0, 2].detach(),
            "low_mult": low_mult[0, 0, 0, 0, 0, 0].detach(),
            "mid_mult": mid_mult[0, 0, 0, 0, 0, 0].detach(),
            "high_mult": high_mult[0, 0, 0, 0, 0, 0].detach(),
            "beta": beta.detach(),
            "contrast": contrast[0, 0].detach(),
        }
        return output

    def forward_with_info(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        output = self.forward(x)
        return output, (self._last_aux or {})
