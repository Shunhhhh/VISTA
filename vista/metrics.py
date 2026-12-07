"""Full-reference RAW image metrics and SIDD evaluation reports."""

from collections import defaultdict

import numpy as np
import torch

from .bayer import split_views


def compute_psnr(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    return float("inf") if mse < 1e-12 else float(20 * np.log10(max_val / np.sqrt(mse)))


def compute_ssim(pred: np.ndarray, target: np.ndarray, max_val: float = 1.0) -> float:
    try:
        from skimage.metrics import structural_similarity as ssim
        H, W = pred.shape[:2]
        win_size = min(7, H, W)
        if win_size % 2 == 0:
            win_size -= 1
        if win_size < 3:
            return float("nan")
        if pred.ndim == 3:
            return float(ssim(pred, target, data_range=max_val,
                              win_size=win_size, channel_axis=2))
        else:
            return float(ssim(pred, target, data_range=max_val,
                              win_size=win_size))
    except ImportError:
        return float("nan")


def compute_lpips(pred_packed, gt_packed, lpips_fn, device):
    """LPIPS on 3ch views (R-Gr-B and R-Gb-B), averaged."""
    pred_t = torch.from_numpy(pred_packed).permute(2, 0, 1).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt_packed).permute(2, 0, 1).unsqueeze(0).to(device)
    v1_p, v2_p = split_views(pred_t)
    v1_g, v2_g = split_views(gt_t)
    lpips_v1 = float(lpips_fn(v1_p, v1_g).item())
    lpips_v2 = float(lpips_fn(v2_p, v2_g).item())
    return (lpips_v1 + lpips_v2) / 2.0


def _mean_or_nan(values):
    """Mean over finite entries; NaN (without a warning) when none exist."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def load_lpips(device):
    """Initialize AlexNet once for a run with paired ground-truth frames."""
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


def report_metrics(metrics, args):
    if not metrics:
        print("\nNo GT found — full-reference metrics skipped.")
        return

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*76}")
    print(f"RESULTS — per-image TTA ({args.tta_steps} steps, "
          f"lr={args.tta_lr}, bs={args.tta_bs}, "
          f"patch={args.tta_patch})")
    print(f"{'='*76}")
    print(f"\n{'Scene':30s} {'Cam':>3s} {'ISO':>4s}  "
          f"{'PSNR(n)':>7s} {'PSNR(d)':>7s} {'Δ':>6s} "
          f"{'SSIM':>6s}")
    print("-" * 76)
    for m in metrics:
        print(f"  {m['scene']:30s} {m['camera']:>3s} {m['iso']:>4d}  "
              f"{m['psnr_noisy']:6.2f}  {m['psnr_denoised']:6.2f}  "
              f"{m['psnr_denoised']-m['psnr_noisy']:+5.2f}  "
              f"{m['ssim']:5.4f}")

    avg = lambda k: np.mean([m[k] for m in metrics])
    print("-" * 76)
    print(f"  {'OVERALL':30s}          "
          f"{avg('psnr_noisy'):6.2f}  {avg('psnr_denoised'):6.2f}  "
          f"{avg('psnr_denoised')-avg('psnr_noisy'):+5.2f}  "
          f"{_mean_or_nan([m['ssim'] for m in metrics]):5.4f}")

    # Per-camera
    cam_map = defaultdict(list)
    for m in metrics:
        cam_map[m["camera"]].append(m)
    print(f"\n{'='*76}")
    print("PER-CAMERA")
    print(f"{'='*76}")
    print(f"{'Cam':>5s} {'#':>3s}  {'PSNR(n)':>7s} {'PSNR(d)':>7s} {'Δ':>6s}  "
          f"{'SSIM':>6s} {'LPIPS':>6s}")
    print("-" * 76)
    for cam in sorted(cam_map):
        items = cam_map[cam]
        print(f"  {cam:>4s} {len(items):3d}  "
              f"{np.mean([m['psnr_noisy'] for m in items]):6.2f}  "
              f"{np.mean([m['psnr_denoised'] for m in items]):6.2f}  "
              f"{np.mean([m['psnr_denoised']-m['psnr_noisy'] for m in items]):+5.2f}  "
              f"{_mean_or_nan([m['ssim'] for m in items]):5.4f}  "
              f"{np.mean([m['lpips'] for m in items]):5.4f}")
    print("-" * 76)
    print(f"\n  → PSNR={avg('psnr_denoised'):.2f} dB  "
          f"SSIM={_mean_or_nan([m['ssim'] for m in metrics]):.4f}  "
          f"LPIPS={avg('lpips'):.4f}")
