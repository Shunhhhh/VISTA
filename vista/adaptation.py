"""Adapt two per-image noise multipliers using masked Bayer crops."""

import time

import numpy as np
import torch
from torch import nn

from .bayer import split_views, merge_views
from .models.vst import f_GAT, f_GAT_inv


class TTAScale(nn.Module):
    """Per-image log multipliers for shot and read noise."""

    def __init__(self, init_log_alpha=0.0, init_log_sigma2=0.0):
        super().__init__()
        self.log_alpha_scale = nn.Parameter(
            torch.tensor([float(init_log_alpha)]))
        self.log_sigma2_scale = nn.Parameter(
            torch.tensor([float(init_log_sigma2)]))

    def forward(self, alpha_algo, sigma2_algo):
        alpha = alpha_algo * torch.exp(self.log_alpha_scale)
        sigma2 = sigma2_algo * torch.exp(self.log_sigma2_scale)
        return alpha, sigma2

    def scales(self):
        with torch.no_grad():
            return (float(torch.exp(self.log_alpha_scale)),
                    float(torch.exp(self.log_sigma2_scale)))


def make_blindspot_batch(x, mask_ratio=0.03):
    """Create blindspot input by replacing masked pixels with random neighbours.

    Uses ONLY vertical neighbours (up / down) to avoid row-noise correlation.
    """
    B, C, H, W = x.shape
    mask = torch.rand((B, C, H, W), device=x.device) < mask_ratio
    rand_idx = torch.randint(0, 2, (B, C, H, W), device=x.device)

    replacement = torch.zeros_like(x)
    replacement = torch.where(rand_idx == 0, torch.roll(x, 1, dims=2), replacement)
    replacement = torch.where(rand_idx == 1, torch.roll(x, -1, dims=2), replacement)

    x_masked = torch.where(mask, replacement, x)
    return x_masked, mask.float()


def masked_l2(pred, target, mask, eps=1e-6):
    """VST-space N2V loss — noise is ≈ i.i.d. N(0,1), L2 is optimal."""
    per_sample = ((pred - target) ** 2 * mask).sum(dim=(1, 2, 3))
    per_sample = per_sample / (mask.sum(dim=(1, 2, 3)) + eps)
    return per_sample.mean()


def _grid_coords(H, W, ps):
    """Non-overlapping tile grid covering the WHOLE image.

    Tiles at stride ps; if the image size is not a multiple of ps, one
    extra edge tile is snapped to the boundary (slight overlap) so no
    pixel is left uncovered.
    """
    hs = list(range(0, max(H - ps, 0) + 1, ps))
    if H > ps and hs[-1] != H - ps:
        hs.append(H - ps)
    ws = list(range(0, max(W - ps, 0) + 1, ps))
    if W > ps and ws[-1] != W - ps:
        ws.append(W - ps)
    return [(h, w) for h in hs for w in ws]


_PERM_ROT = {                       # torch.rot90(k, dims=(1, 2))
    0: [0, 1, 2, 3],                # identity
    1: [1, 3, 0, 2],                # R→Gr→B→Gb→R
    2: [3, 2, 1, 0],                # R↔B, Gr↔Gb
    3: [2, 0, 3, 1],
}
_PERM_FLIP = [1, 0, 3, 2]           # torch.flip(dims=(2,)) → R↔Gr, Gb↔B


def _stack_grid_crops(packed_t, coord_list, ps):
    """Crops at given grid coords with CFA-consistent dihedral aug → [n,4,ps,ps].

    Equivalent to applying the same rot90/flip to the unpacked RGGB mosaic and
    re-packing, i.e. every crop is a physically realisable sensor image.
    """
    crops = []
    for h0, w0 in coord_list:
        c = packed_t[:, h0:h0 + ps, w0:w0 + ps]
        k = int(np.random.randint(4))
        do_flip = np.random.rand() < 0.5
        perm = list(_PERM_ROT[k])
        if k:
            c = torch.rot90(c, k, dims=(1, 2))
        if do_flip:
            c = torch.flip(c, dims=(2,))
            # Spatial op composition: rot90 applied first, so
            # combined[ch] = rot_perm[flip_perm[ch]].
            perm = [perm[j] for j in _PERM_FLIP]
        if perm != [0, 1, 2, 3]:
            c = c[perm]
        crops.append(c)
    return torch.stack(crops)


def tta_adapt(denoiser, packed_noisy, alpha_algo, sigma2_algo,
              device, args, init_log=(0.0, 0.0)):
    """Train (θ_α, θ_σ²) on crops of one image via N2V loss.

    denoiser: callable with signature (x, sigma, norm_equiv) → denoised x
              (e.g. DRUNet or FFDNet).

    Runs for args.tta_steps passes over ALL tiles of the image. Each pass
    shuffles the grid, batches by bs, and does one optimizer step per batch.

    Optimisation modes
    ------------------
    joint (default)            both θ updated together by one AdamW.
    alternating (--tta_alternate)
                               block-coordinate descent: α→σ² phases (or
                               σ²→α via --tta_alt_start), repeated
                               --tta_alt_cycles times. In every phase the
                               other parameter is frozen (requires_grad=False)
                               so it receives no gradient and AdamW skips it.
                               Phases are counted in OPTIMIZER STEPS (not
                               passes), so cycles is only bounded by the
                               total step budget. mask_ratio keeps ramping
                               over the global pass index.

    Returns (tta_module, last_loss, timing_dict).
    """
    t_start = time.perf_counter()

    tta = TTAScale(*init_log).to(device)
    anchor = [p.detach().clone() for p in tta.parameters()]

    # Full packed image on GPU once — crops are cheap slices
    packed_t = torch.from_numpy(packed_noisy).permute(2, 0, 1).to(device)
    packed_t = torch.clamp(packed_t, 0, 1)

    bs = args.tta_bs

    coords = _grid_coords(packed_t.shape[1], packed_t.shape[2],
                          args.tta_patch)
    batches_per_step = (len(coords) + bs - 1) // bs
    total_opt_steps = args.tta_steps * batches_per_step

    # ── Alternating (block-coordinate) schedule ─────────────────────────
    # Phase lengths are counted in OPTIMIZER STEPS, not passes, so
    # --tta_alt_cycles is not limited by --tta_steps: with 5 passes and
    # 3 batches/pass (15 steps) up to 7 α↔σ² cycles fit.
    alt = bool(getattr(args, "tta_alternate", False))
    alt_cycles = 0
    alt_start = getattr(args, "tta_alt_start", "alpha")
    phase_bounds = None
    phase_params = None
    if alt:
        alt_cycles = max(1, int(getattr(args, "tta_alt_cycles", 1)))
        max_cycles = max(1, total_opt_steps // 2)
        if alt_cycles > max_cycles:
            print(f"  [TTA] --tta_alt_cycles {alt_cycles} needs ≥{2 * alt_cycles} "
                  f"optimizer steps; reduced to {max_cycles} "
                  f"({total_opt_steps} steps total)")
            alt_cycles = max_cycles
        n_phases = 2 * alt_cycles
        phase_bounds = [round(i * total_opt_steps / n_phases)
                        for i in range(n_phases + 1)]
        other = "sigma2" if alt_start == "alpha" else "alpha"
        phase_params = [alt_start if i % 2 == 0 else other
                        for i in range(n_phases)]

    def _set_active(active):
        """None = both trainable; otherwise the named θ is the only one."""
        tta.log_alpha_scale.requires_grad_(active in (None, "alpha"))
        tta.log_sigma2_scale.requires_grad_(active in (None, "sigma2"))

    active_now = phase_params[0] if alt else None
    _set_active(active_now)
    # One optimizer over BOTH θ: a frozen parameter receives no gradient, so
    # AdamW skips it. Its per-parameter state simply resumes from its own last
    # active step when the phase comes back around.
    optimizer = torch.optim.AdamW(tta.parameters(), lr=args.tta_lr)

    # ── LR schedule ─────────────────────────────────────────────────────
    # "global" (legacy): one cosine over the whole step budget. In
    #         alternating mode the later phases inherit the decayed tail of
    #         the previous phase, so the effective step size shrinks exactly
    #         where a block-coordinate phase wants to move.
    # "phase" (default, alternating mode only): a fresh cosine over EACH
    #         phase — every α/σ² phase starts at full lr and anneals to
    #         lr_min_frac·lr.
    lr_sched = getattr(args, "tta_lr_schedule", "phase")
    base_lr = float(args.tta_lr)
    lr_min = base_lr * float(getattr(args, "tta_lr_min_frac", 0.0))

    def _phase_index(g):
        if not alt:
            return 0
        j = int(np.searchsorted(phase_bounds, g, side="right")) - 1
        return min(max(j, 0), len(phase_params) - 1)

    def _lr_at(g):
        if lr_sched == "phase" and alt:
            j = _phase_index(g)
            a, b = phase_bounds[j], phase_bounds[j + 1]
            frac = (g - a) / max(b - a, 1)
        else:
            frac = g / max(total_opt_steps, 1)
        frac = min(max(frac, 0.0), 1.0)
        return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + np.cos(np.pi * frac))

    last_loss = 0.0
    gstep = 0
    for step in range(1, args.tta_steps + 1):
        mask_ratio =0.05

        order = np.random.permutation(len(coords))
        batches = [[coords[j] for j in order[i:i + bs]]
                   for i in range(0, len(order), bs)]

        step_loss = 0.0
        for batch_coords in batches:
            if alt:
                k = int(np.searchsorted(phase_bounds, gstep, side="right")) - 1
                k = min(max(k, 0), len(phase_params) - 1)
                if phase_params[k] != active_now:
                    active_now = phase_params[k]
                    _set_active(active_now)

            crops = _stack_grid_crops(packed_t, batch_coords, args.tta_patch)
            n = crops.shape[0]
            a_b = torch.full((n,), float(alpha_algo), device=device)
            s_b = torch.full((n,), float(sigma2_algo), device=device)

            alpha, sigma2 = tta(a_b, s_b)

            # Split views: [R,Gr,B] / [R,Gb,B]
            v1, v2 = split_views(crops)

            v1_vst = f_GAT(v1, alpha, sigma2, target_sigma=1.0)
            v2_vst = f_GAT(v2, alpha, sigma2, target_sigma=1.0)

            v1_masked, mask1 = make_blindspot_batch(v1_vst, mask_ratio=mask_ratio)
            v2_masked, mask2 = make_blindspot_batch(v2_vst, mask_ratio=mask_ratio)

            # Frozen denoiser — gradient flows through to θ only
            v1_den = denoiser(v1_masked, sigma=1.0, norm_equiv=True)
            v2_den = denoiser(v2_masked, sigma=1.0, norm_equiv=True)

            vst_loss = (masked_l2(v1_den, v1_vst, mask1)
                        + masked_l2(v2_den, v2_vst, mask2)) * 0.5

            # Pixel-space auxiliary — main PSNR-aligned loss (round-trip stability)
            v1_out = f_GAT_inv(v1_den, alpha, sigma2, target_sigma=1.0)
            v2_out = f_GAT_inv(v2_den, alpha, sigma2, target_sigma=1.0)
            pred = merge_views(v1_out, v2_out)
            pix_mask = ((mask1[:, 0:1] + mask2[:, 0:1]) > 0).float().expand(
                -1, 4, -1, -1)
            pix_loss = masked_l2(torch.clamp(pred, 0, 1), crops, pix_mask)

            # Scale regularization — penalize deviation from ×1.0
            a_scale = torch.exp(tta.log_alpha_scale)
            s_scale = torch.exp(tta.log_sigma2_scale)
            reg_loss = 0.01 * ((a_scale - 1.0) ** 2 + (s_scale - 1.0) ** 2)

            loss = vst_loss + pix_loss + reg_loss

            lr_now = _lr_at(gstep)
            for group in optimizer.param_groups:
                group["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            # Loose numeric safety net (NOT a trust region)
            if args.tta_max_dev > 0:
                with torch.no_grad():
                    for p, p0 in zip(tta.parameters(), anchor):
                        hi = p0 + args.tta_max_dev
                        lo = p0 - args.tta_max_dev
                        p.data = torch.max(torch.min(p.data, hi), lo)

            gstep += 1
            step_loss += loss.item()
        last_loss = step_loss / max(batches_per_step, 1)

    tta_time = time.perf_counter() - t_start
    n_patches_total = len(coords) * args.tta_steps

    timing = {
        "tta_time_s": tta_time,
        "total_steps": total_opt_steps,
        "n_coords": len(coords),
        "n_patches_total": n_patches_total,
        "tta_patch": args.tta_patch,
        "bs": bs,
        "alternate": alt,
        "alt_cycles": alt_cycles,
        "alt_start": alt_start if alt else "",
        "phase_steps": ([phase_bounds[i + 1] - phase_bounds[i]
                         for i in range(len(phase_bounds) - 1)]
                        if alt else [total_opt_steps]),
        "lr_schedule": "phase" if (lr_sched == "phase" and alt) else "global",
    }
    return tta, last_loss, timing
