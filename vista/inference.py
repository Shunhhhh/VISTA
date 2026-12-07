"""Full-frame and shift-tiled inference using adapted noise parameters."""

import numpy as np
import torch
import torch.nn.functional as torch_F

from .noise_estimation import ALPHA_MIN, ALPHA_MAX, SIGMA2_MIN, SIGMA2_MAX, fuse_pg_image_local


@torch.no_grad()
def tta_denoise(drunet, packed_noisy, alpha, sigma2, device):
    """Full-image VST + DRUNet with explicit final (α, σ²) scalars."""
    a_t = torch.tensor([float(alpha)], device=device)
    s_t = torch.tensor([float(sigma2)], device=device)
    x = torch.from_numpy(packed_noisy).permute(2, 0, 1).unsqueeze(0).to(device)
    out = torch.clamp(drunet(x, a_t, s_t), 0, 1)
    return out.squeeze(0).permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def tta_denoise_patches_shift(drunet, packed_noisy, device,
                             alpha_global, sigma2_global, scale_alpha, scale_sigma2,
                             alpha_img_raw, sigma2_img_raw, patch_size=768, pad=32,
                             gamma=0.0, bic_scale=1.0):
    """Fuse the image and patch noise fits before applying the learned TTA scales."""
    H, W, C = packed_noisy.shape
    if pad < 0 or patch_size <= 2 * pad:
        raise ValueError("patch_size must be greater than twice the nonnegative shift_pad")
    if min(H, W) <= pad:
        return tta_denoise(drunet, packed_noisy, alpha_global, sigma2_global, device)
    # Discard the context border when stitching adjacent patch predictions.
    shift = patch_size - 2 * pad

    x = torch.from_numpy(packed_noisy).permute(2, 0, 1).unsqueeze(0).to(device)
    x = torch_F.pad(x, (pad, pad, pad, pad), mode='reflect')
    _, _, H_pad, W_pad = x.shape

    # Fallback: image too small
    if H_pad < patch_size or W_pad < patch_size:
        a_t = torch.tensor([float(alpha_global)], device=device)
        s_t = torch.tensor([float(sigma2_global)], device=device)
        out = torch.clamp(drunet(x, a_t, s_t), 0, 1)
        return out[..., pad:pad+H, pad:pad+W].squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)

    denoised = torch.zeros_like(x)

    for i in range(0, H_pad, shift):
        for j in range(0, W_pad, shift):
            h_end = min(i + patch_size, H_pad)
            w_end = min(j + patch_size, W_pad)
            h_start = h_end - patch_size
            w_start = w_end - patch_size

            patch = x[..., h_start:h_end, w_start:w_end]

            patch_np = patch.squeeze(0).permute(1, 2, 0).cpu().numpy()
            G1p = patch_np[:, :, 1].astype(np.float64)
            G2p = patch_np[:, :, 2].astype(np.float64)
            ap, sp, _ = fuse_pg_image_local(
                G1p, G2p, alpha_img_raw, sigma2_img_raw, gamma=gamma,
                bic_scale=bic_scale)
            a_val = float(np.clip(ap, ALPHA_MIN, ALPHA_MAX)) * scale_alpha
            s_val = float(np.clip(sp, SIGMA2_MIN, SIGMA2_MAX)) * scale_sigma2

            a_t = torch.tensor([a_val], device=device, dtype=torch.float32)
            s_t = torch.tensor([s_val], device=device, dtype=torch.float32)
            out = torch.clamp(drunet(patch, a_t, s_t), 0, 1)

            denoised[..., h_start + pad:h_end - pad,
                     w_start + pad:w_end - pad] = out[..., pad:patch_size-pad, pad:patch_size-pad]

        if device.type == "cuda":
            torch.cuda.empty_cache()

    denoised = denoised[..., pad:pad+H, pad:pad+W]
    return denoised.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
