"""Generalized Anscombe transform and its inverse."""

import torch


def _broadcast_noise_param(p, x):
    """Broadcast alpha/sigma2 to match x's spatial dims.

    Supports: [B], [B,C], [B,H,W], [1,H,W], [B,1,H,W], [B,C,H,W]
    """
    p = p.clamp(min=1e-10)
    if p.dim() == 1:                         # [B] -> [B, 1, 1, 1]
        p = p.view(-1, 1, 1, 1)
    elif p.dim() == 2:                       # [B, C] -> [B, C, 1, 1]
        p = p.unsqueeze(-1).unsqueeze(-1)
    elif p.dim() == 3:                       # [B, H, W] -> [B, 1, H, W]
        p = p.unsqueeze(1)
    elif p.dim() == 4 and p.shape[1] == 1:   # [B, 1, H, W] -> keep
        pass
    elif p.dim() == 4 and p.shape[1] > 1:    # [B, C, H, W] -> keep
        pass
    return p


def f_GAT(x, alpha, sigma2, target_sigma=1.0, eps=1e-10):
    """Forward VST: x ∈ [0,1] → stabilized domain ~ N(0, target_sigma²).

    Args:
        x:          [B, C, H, W] pixel values in [0, 1]
        alpha:      [B] scalar, [B, 1, H, W] spatial map, or [B, C, H, W]
        sigma2:     [B] scalar, [B, 1, H, W] spatial map, or [B, C, H, W]
        target_sigma: desired output noise std (default 1.0)
    """
    a = _broadcast_noise_param(alpha, x)
    b = _broadcast_noise_param(sigma2, x)

    small_mask = (a < 1e-10).float()

    # Dividing intensity by the shot coefficient expresses read variance in units of alpha².
    sigma2_gat = b / (a * a)
    z = x / a.clamp(min=eps)
    vst_normal = 2.0 * torch.sqrt((z + 3.0/8.0 + sigma2_gat).clamp(min=0.0)) * target_sigma

    vst_small = x / torch.sqrt(b.clamp(min=eps)) * target_sigma

    return small_mask * vst_small + (1.0 - small_mask) * vst_normal


def f_GAT_inv(y, alpha, sigma2, target_sigma=1.0, eps=1e-10):
    """Inverse VST: stabilized domain → [0, 1] pixel domain.

    Accepts spatial alpha/sigma2 maps (same shapes as f_GAT).
    """
    y = y / target_sigma

    a = _broadcast_noise_param(alpha, y)
    b = _broadcast_noise_param(sigma2, y)

    small_mask = (a < 1e-10).float()

    sigma2_gat = b / (a * a)

    y2 = y * y
    x_normal = a * (
        0.25 * y2
        + 0.25 * (3.0/2.0)**0.5 * y.pow(-1)
        - 11.0/8.0 * y.pow(-2)
        + 5.0/8.0 * (3.0/2.0)**0.5 * y.pow(-3)
        - 1.0/8.0
        - sigma2_gat
    )

    x_small = y * torch.sqrt(b.clamp(min=eps))

    return torch.clamp(small_mask * x_small + (1.0 - small_mask) * x_normal, 0.0, 1.0)
