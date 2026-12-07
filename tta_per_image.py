"""Run per-image VISTA adaptation and evaluation on SIDD RAW images."""

import argparse
import os

import numpy as np
import torch
from tqdm import tqdm

from vista.adaptation import tta_adapt
from vista.inference import tta_denoise, tta_denoise_patches_shift
from vista.metrics import compute_lpips, compute_psnr, compute_ssim, load_lpips, report_metrics
from vista.models.denoiser import load_denoiser
from vista.noise_estimation import estimate_image_noise
from vista.sidd import CAMERA_BAYER, find_scenes, pack_camera_raw, read_raw, read_sidd_metadata

# Each position indexes the corresponding scale in a warm-start checkpoint.
CHECKPOINT_CAMERAS = ("GP", "IP", "S6", "N6", "G4")


def parse_args():
    """Paths supplied on the command line are resolved from the working directory."""
    parser = argparse.ArgumentParser(
        description="Adapt the noise model and denoise SIDD RAW frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data_dir", required=True, metavar="DATA_DIR",
                        help="SIDD Medium RAW Data directory")
    parser.add_argument("--drunet_ckpt", type=str,
                        default="checkpoints/DRUnet/drunet_color.pth", metavar="FILE",
                        help="Pretrained color DRUNet checkpoint")
    parser.add_argument("--denoiser", type=str, default="drunet",
                        choices=["drunet", "ffdnet"],
                        help="Backbone denoiser: drunet | ffdnet")
    parser.add_argument("--ffdnet_ckpt", type=str,
                        default="checkpoints/FFDNet/ffdnet_color.pth", metavar="FILE",
                        help="Pretrained FFDNet weights (--denoiser ffdnet)")
    parser.add_argument("--init_ckpt", type=str, default=None,
                        help="Optional per-camera ckpt: init θ at the "
                             "camera's Medium scale instead of ×1.0")
    parser.add_argument("--scene_list", "--train_txt", dest="scene_list", metavar="FILE",
                        help="Optional scene list, one directory per line relative to "
                             "--data_dir or absolute. Omit to scan held-out scenes.")
    parser.add_argument("--cameras", nargs="*", choices=tuple(CAMERA_BAYER), type=str.upper,
                        help="Limit evaluation to these SIDD cameras")
    parser.add_argument("--max_scenes", type=int, metavar="N",
                        help="Process at most N selected RAW frames")
    # ── TTA budget ──────────────────────────────────────────────────────
    parser.add_argument("--tta_steps", type=int, default=5,
                        help="Full passes over all tiles per image")
    parser.add_argument("--tta_bs", type=int, default=4,
                        help="Crops per TTA step")
    parser.add_argument("--tta_patch", type=int, default=512,
                        help="Packed crop size for TTA")
    parser.add_argument("--tta_loss", choices=["legacy", "raw"], default="legacy",
                        help="legacy uses VST and pixel losses; raw scores each "
                             "masked view in RAW units normalized by a fixed variance")
    parser.add_argument("--tta_lr", type=float, default=0.01,
                        help="Initial AdamW learning rate for the two noise scales")
    parser.add_argument("--tta_lr_schedule", type=str, default="phase",
                        choices=["global", "phase"],
                        help="global = one cosine over the whole step budget "
                             "(legacy); phase = a fresh cosine per α/σ² phase, "
                             "only applied under --tta_alternate")
    parser.add_argument("--tta_lr_min_frac", type=float, default=0.0,
                        help="LR floor as a fraction of --tta_lr (0 = anneal "
                             "all the way to zero at the end of each phase)")
    parser.add_argument("--tta_max_dev", type=float, default=1.5,
                        help="Numeric safety clamp |θ−θ₀| (×0.22…×4.5); "
                             "0 = off")
    parser.add_argument("--tta_alternate", action="store_true",
                        help="Alternating (block-coordinate) optimisation of "
                             "(θ_α, θ_σ²): freeze one parameter and optimise "
                             "the other, instead of joint AdamW")
    parser.add_argument("--tta_alt_cycles", type=int, default=5,
                        help="Number of α→σ² alternation cycles under "
                             "--tta_alternate; the optimizer-step budget "
                             "is split evenly over 2*cycles phases")
    parser.add_argument("--tta_alt_start", type=str, default="alpha",
                        choices=["alpha", "sigma2"],
                        help="Parameter optimised in the first phase")
    # Inference
    parser.add_argument("--patch_size", type=int, default=256,
                        help="Patch size (0 = full image)")
    parser.add_argument("--patch_overlap", type=int, default=32,
                        help="Accepted for compatibility; shift inference ignores overlap")
    parser.add_argument("--shift_pad", type=int, default=32,
                        help="Border padding for shift mode")
    parser.add_argument("--gamma", type=float, default=0.0,
                        help="Prior log-odds for the patch fit; positive values increase its weight")
    parser.add_argument("--bic_scale", type=float, default=1.0,
                        help="Scale ΔBIC in image_local fusion (<1 → smoother "
                             "λ, since ΔBIC ∝ n_tiles)")
    parser.add_argument("--save_scales", type=str,
                        default="checkpoints/SIDD_TTA/tta_scales.pth", metavar="FILE",
                        help="Output file for per-image scales; an empty path disables saving")
    parser.add_argument("--vis_dir", type=str, default="result", metavar="DIR",
                        help="Directory to save RGB visualization (denoised + GT)")
    parser.add_argument("--tone_curve", "--isp_tone", dest="tone_curve", metavar="MAT_FILE",
                        help="Optional MATLAB file containing the tc lookup table for RGB previews")
    parser.add_argument("--asn_order", choices=["swapped", "spec"],
                        default="swapped",
                        help="AsShotNeutral handling: 'swapped' = historic "
                             "R/B reversal (default, keeps old numbers); "
                             "'spec' = DNG CFA-plane order as in "
                             "simple-camera-pipeline")
    parser.add_argument("--drunet_nc", type=int, nargs="+",
                        default=[64, 128, 256, 512], help="DRUNet channel widths by stage")
    parser.add_argument("--drunet_nb", type=int, default=4, help="Residual blocks per DRUNet stage")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for crops and masks")
    return parser.parse_args()


def load_initial_scales(checkpoint):
    init_table = None
    if checkpoint:
        base = torch.load(checkpoint, map_location="cpu",
                          weights_only=False)
        state = base.get("noise_params", base)
        # Historical checkpoint axis order.
        init_table = {
            cam: (float(state["camera_log_alpha_scale"][i]),
                  float(state["camera_log_sigma2_scale"][i]))
            for i, cam in enumerate(CHECKPOINT_CAMERAS)}
        print(f"[TTA] warm start from {checkpoint}: "
              + " ".join(f"{c}:{np.exp(v[0]):.2f}/{np.exp(v[1]):.2f}"
                         for c, v in init_table.items()))

    return init_table


def main():
    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint = args.ffdnet_ckpt if args.denoiser == "ffdnet" else args.drunet_ckpt
    adapter = load_denoiser(args.denoiser, checkpoint, device, args.drunet_nc, args.drunet_nb)

    init_table = load_initial_scales(args.init_ckpt)
    test_entries = find_scenes(args.data_dir, args.scene_list, args.cameras, args.max_scenes)
    has_gt = any(os.path.isfile(path.replace("NOISY", "GT")) for path, *_ in test_entries)
    lpips_fn = load_lpips(device) if has_gt else None
    if args.tta_alternate:
        tta_mode = (f"alternating α↔σ² ×{args.tta_alt_cycles} cycle(s), "
                    f"start={args.tta_alt_start}")
    else:
        tta_mode = "joint (both θ in one AdamW)"
    print(f"[TTA] budget: {args.tta_steps} passes × ALL tiles "
          f"(patch={args.tta_patch} packed, bs={args.tta_bs}), "
          f"lr={args.tta_lr}")
    print(f"[TTA] mode: {tta_mode}, loss={args.tta_loss}")
    print(f"[TTA] lr schedule: {args.tta_lr_schedule} "
          f"(min_frac={args.tta_lr_min_frac})")
    print("")

    # ── Per-image: TTA → infer → metrics ────────────────────────────────
    metrics = []
    learned_scales = {}

    for noisy_path, scene_dir, camera, iso in tqdm(test_entries, desc="TTA"):
        dir_basename = os.path.basename(scene_dir)
        img_basename = os.path.splitext(os.path.basename(noisy_path))[0]
        scene_name = f"{dir_basename}/{img_basename}"
        pattern = CAMERA_BAYER[camera]

        packed_noisy = pack_camera_raw(read_raw(noisy_path), pattern)
        a_algo, s_algo = estimate_image_noise(packed_noisy)

        # ── TTA on this image ──────────────────────────────────────────
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        init_log = init_table.get(camera, (0.0, 0.0)) if init_table else (0.0, 0.0)
        tta, tta_loss, tta_timing = tta_adapt(
            adapter.backbone, packed_noisy, a_algo, s_algo, device, args,
            init_log=init_log)
        mem_tta_mib = (torch.cuda.max_memory_allocated() / 1024**2
                       if device.type == "cuda" else 0.0)
        tta_patches_total = tta_timing["n_patches_total"]
        tta_ms_per_patch = tta_timing["tta_time_s"] * 1000.0 / max(tta_patches_total, 1)
        a_scale, s_scale = tta.scales()
        learned_scales[scene_name] = {
            "alpha_scale": a_scale, "sigma2_scale": s_scale,
            "alpha_algo": a_algo, "sigma2_algo": s_algo,
            "camera": camera, "iso": iso, "tta_loss": tta_loss,
            "tta_objective": args.tta_loss,
            "tta_time_s": tta_timing["tta_time_s"],
            "tta_patches": tta_patches_total,
            "tta_steps": args.tta_steps,
            "tta_alternate": tta_timing["alternate"],
            "tta_alt_cycles": tta_timing["alt_cycles"],
            "tta_alt_start": tta_timing["alt_start"],
            "tta_phase_steps": tta_timing["phase_steps"],
            "tta_lr_schedule": tta_timing["lr_schedule"],
            "tta_n_coords": tta_timing["n_coords"],
            "tta_ms_per_patch": tta_ms_per_patch,
            "mem_tta_mib": mem_tta_mib,
        }

        # ── Immediate inference with the adapted scales (explicit) ─────
        a_final = a_algo * a_scale     # a_algo already clipped
        s_final = s_algo * s_scale
        try:
            if args.patch_size > 0:
                denoised_packed = tta_denoise_patches_shift(
                    adapter, packed_noisy, device,
                    alpha_global=a_final, sigma2_global=s_final,
                    scale_alpha=a_scale, scale_sigma2=s_scale,
                    patch_size=args.patch_size, pad=args.shift_pad,
                    gamma=args.gamma, bic_scale=args.bic_scale,
                    alpha_img_raw=a_algo, sigma2_img_raw=s_algo)
            else:
                denoised_packed = tta_denoise(
                    adapter, packed_noisy, a_final, s_final, device)
        except Exception as e:
            print(f"  [ERROR] {scene_name}: {e}")
            continue

        # ── GT metrics (evaluation only — never touched during TTA) ────
        gt_path = noisy_path.replace("NOISY", "GT")
        raw_gt = None
        if os.path.exists(gt_path):
            raw_gt = read_raw(gt_path)
            packed_gt = pack_camera_raw(raw_gt, pattern)

            psnr_val = compute_psnr(denoised_packed, packed_gt)
            metrics.append({
                "scene": scene_name,
                "camera": camera,
                "iso": iso,
                "psnr_noisy": compute_psnr(packed_noisy, packed_gt),
                "psnr_denoised": psnr_val,
                "ssim": compute_ssim(denoised_packed, packed_gt),
                "lpips": compute_lpips(denoised_packed, packed_gt,
                                       lpips_fn, device),
            })

        # Render RGB images for visualization.
        if args.vis_dir:
            try:
                from vista.isp import save_previews
                meta = read_sidd_metadata(noisy_path.replace("NOISY", "METADATA"), args.asn_order)
                save_previews(args.vis_dir, camera, pattern, meta, packed_noisy, denoised_packed,
                              raw_gt, dir_basename, img_basename, args.tone_curve)
            except Exception as e:
                print(f"  [VIS ERROR] {scene_name}: {type(e).__name__}: {e} "
                      f"(expected metadata: "
                      f"{noisy_path.replace('NOISY', 'METADATA')})")

    # ── Save learned scales ─────────────────────────────────────────────
    if args.save_scales:
        os.makedirs(os.path.dirname(args.save_scales) or ".", exist_ok=True)
        torch.save(learned_scales, args.save_scales)
        print(f"\n[Scales] {len(learned_scales)} images → {args.save_scales}")

    report_metrics(metrics, args)


if __name__ == "__main__":
    main()
