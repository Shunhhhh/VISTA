"""Color DRUNet backbone used by VISTA."""

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Bias-free residual block for DRUNet."""
    def __init__(self, in_channels=64, out_channels=64):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return x + self.res(x)


class DRUNet(nn.Module):
    """DRUNet: Deep Residual U-Net for blind denoising.

    Adapted from DPIR (https://github.com/cszn/DPIR).

    Input: image concatenated with noise_level_map → in_nc+1 channels.
    Uses bias-free convolutions throughout.
    """

    def __init__(self, in_nc=3, nc=(64, 128, 256, 512), nb=4):
        """
        Args:
            in_nc: input image channels (3 for color, 1 for grayscale)
            nc:    feature channels per scale
            nb:    number of ResBlocks per scale
        """
        super().__init__()
        self.in_nc = in_nc
        out_nc = in_nc

        # Head: image + noise_level_map → nc[0]
        self.m_head = nn.Conv2d(in_nc + 1, nc[0], 3, padding=1, bias=False)

        # ── Downsample ────────────────────────────────────────────────
        self.m_down1 = nn.Sequential(
            *[ResBlock(nc[0], nc[0]) for _ in range(nb)],
            nn.Conv2d(nc[0], nc[1], 2, stride=2, bias=False),
        )
        self.m_down2 = nn.Sequential(
            *[ResBlock(nc[1], nc[1]) for _ in range(nb)],
            nn.Conv2d(nc[1], nc[2], 2, stride=2, bias=False),
        )
        self.m_down3 = nn.Sequential(
            *[ResBlock(nc[2], nc[2]) for _ in range(nb)],
            nn.Conv2d(nc[2], nc[3], 2, stride=2, bias=False),
        )

        # ── Body ──────────────────────────────────────────────────────
        self.m_body = nn.Sequential(
            *[ResBlock(nc[3], nc[3]) for _ in range(nb)]
        )

        # ── Upsample ──────────────────────────────────────────────────
        self.m_up3 = nn.Sequential(
            nn.ConvTranspose2d(nc[3], nc[2], 2, stride=2, bias=False),
            *[ResBlock(nc[2], nc[2]) for _ in range(nb)],
        )
        self.m_up2 = nn.Sequential(
            nn.ConvTranspose2d(nc[2], nc[1], 2, stride=2, bias=False),
            *[ResBlock(nc[1], nc[1]) for _ in range(nb)],
        )
        self.m_up1 = nn.Sequential(
            nn.ConvTranspose2d(nc[1], nc[0], 2, stride=2, bias=False),
            *[ResBlock(nc[0], nc[0]) for _ in range(nb)],
        )

        # Tail: nc[0] → out_nc
        self.m_tail = nn.Conv2d(nc[0], out_nc, 3, padding=1, bias=False)

    def forward(self, x, sigma=1.0, norm_equiv=True):
        """
        Args:
            x:          [B, C, H, W] input image
            sigma:      noise level scalar (in same scale as x)
            norm_equiv: if True, normalize x to [0,1] and adjust sigma
                        (per-sample normalization for batch robustness)
        Returns:
            [B, C, H, W] denoised image
        """
        if norm_equiv:
            # Per-sample normalization: each sample independently → [0, 1]
            # This is more robust than batch-level normalization when
            # samples have different brightness (e.g. different ISOs)
            x_min = x.amin(dim=(1, 2, 3), keepdim=True)
            x_max = x.amax(dim=(1, 2, 3), keepdim=True)
            lam = (x_max - x_min).clamp(min=1e-8)
            x_norm = (x - x_min) / lam
            sigma_norm = sigma / lam.squeeze()  # [B]
            import os
            if os.environ.get("DRUNET_DEBUG"):
                print(f"  [DRUNet norm_equiv] VST range=[{x_min.item():.2f}, {x_max.item():.2f}] "
                      f"lam={lam.item():.2f} sigma={sigma}→sigma_norm={sigma_norm.item():.4f}")
        else:
            x_norm = x
            sigma_norm = sigma

        B, C, H, W = x_norm.shape

        # Pad to multiple of 8 (2³ down/up sample layers)
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        if pad_h > 0 or pad_w > 0:
            x_norm = F.pad(x_norm, (0, pad_w, 0, pad_h),
                           mode='constant', value=float(x_norm.mean()))

        # Build noise level map: constant across spatial dims
        if isinstance(sigma_norm, (int, float)):
            sigma_norm = torch.full((B,), float(sigma_norm),
                                    device=x.device, dtype=x.dtype)
        noise_map = sigma_norm.view(B, 1, 1, 1).expand(B, 1,
                        x_norm.shape[2], x_norm.shape[3])

        # The pretrained color model expects RGB plus a fourth noise-level channel.
        x0 = torch.cat((x_norm, noise_map), dim=1)  # [B, C+1, H, W]

        # UNet forward with skip connections
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x_body = self.m_body(x4)
        x_up3 = self.m_up3(x_body + x4)
        x_up2 = self.m_up2(x_up3 + x3)
        x_up1 = self.m_up1(x_up2 + x2)
        x_out = self.m_tail(x_up1 + x1)

        # Crop back to original size
        x_out = x_out[:, :, :H, :W]

        if norm_equiv:
            x_out = x_out * lam + x_min

        return x_out
