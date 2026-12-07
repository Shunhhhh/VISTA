"""Fit the Poisson–Gaussian noise model and fuse image and patch estimates."""

import math
import numpy as np


ALPHA_MIN, ALPHA_MAX = 1e-6, 1e-1
SIGMA2_MIN, SIGMA2_MAX = 1e-10, 5e-3


def _huber_plane_subtract(tile, delta=1.345, max_iter=3):
    """Fit and subtract an affine plane from a tile using Huber loss.

    Removes row-noise DC offsets and smooth scene gradients that would
    otherwise inflate the local variance estimate.

    Args:
        tile: [H, W] image tile (typically 32×32)
        delta: Huber loss threshold in MAD units (default 1.345 ≈ 95% efficiency)
        max_iter: IRLS iterations

    Returns:
        residuals: [H, W] tile with fitted plane subtracted
    """
    H, W = tile.shape
    yy, xx = np.mgrid[0:H, 0:W]
    yy = yy.ravel().astype(np.float64)
    xx = xx.ravel().astype(np.float64)
    z = tile.ravel().astype(np.float64)

    A = np.column_stack([xx, yy, np.ones_like(xx)])  # [H*W, 3]
    coeffs = np.linalg.lstsq(A, z, rcond=None)[0]

    for _ in range(max_iter):
        pred = A @ coeffs
        resid = z - pred
        mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        mad = max(mad, 1e-8)

        r_scaled = np.abs(resid) / (delta * mad)
        with np.errstate(divide='ignore', invalid='ignore'):
            w = np.where(r_scaled <= 1.0, 1.0, 1.0 / r_scaled)
        w = np.nan_to_num(w, nan=1.0, posinf=1.0, neginf=1.0)

        # Weighted normal equations: (AᵀWA)β = AᵀWz via row-scaled A
        Aw = A * w[:, np.newaxis]
        try:
            coeffs = np.linalg.solve(Aw.T @ A, Aw.T @ z)
        except np.linalg.LinAlgError:
            break

    plane = (coeffs[0] * xx + coeffs[1] * yy + coeffs[2]).reshape(H, W)
    return tile - plane


def _winsorized_variance(x, alpha=0.02):
    """Winsorized variance: clip extreme values to quantiles before var().

    Args:
        x: 1D array of values
        alpha: fraction to clip from each tail (default 0.05 → 5% each side)
    """
    lo = np.percentile(x, alpha * 100)
    hi = np.percentile(x, (1.0 - alpha) * 100)
    x_w = np.clip(x, lo, hi)
    return float(np.var(x_w, ddof=1))


def _theil_sen_init(x, y):
    """Theil–Sen robust initial slope/intercept for PG fitting.

    Sorts by x, takes median of consecutive pairwise slopes,
    then median of intercepts.  O(N log N), breakdown point ≈ 29%.

    Args:
        x: mean brightness per tile [N]
        y: variance per tile [N]

    Returns:
        (slope, intercept)
    """
    if len(x) < 2:
        return 1e-4, 1e-6
    # Filter NaN/inf
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0)
    if ok.sum() < 2:
        return 1e-4, 1e-6
    x, y = x[ok], y[ok]
    idx = np.argsort(x)
    x_s = x[idx]
    y_s = y[idx]
    dx = np.diff(x_s)
    valid = dx > 1e-12
    if valid.sum() == 0:
        return 1e-4, float(np.median(y))
    slopes = np.diff(y_s)[valid] / dx[valid]
    slope = float(np.median(slopes))
    if not np.isfinite(slope) or slope <= 0:
        slope = 1e-4
    intercept = float(np.median(y - slope * x))
    if not np.isfinite(intercept):
        intercept = 1e-6
    return max(slope, 1e-8), intercept


def _compute_sigma_z(x, y, a, b):
    """No-reference stabilised-domain noise level.

    If the PG parameters (a,b) are correct, the variance ratio
        q_t = y_t / (a·x_t + b + 3/8·a²)
    should be ≈ 1 for all tiles.  σz = √median(q) measures how close
    the fit is to the unit-variance target.  |log σz| ≈ 0 means perfect.

    Args:
        x: mean brightness per tile [N]
        y: variance per tile [N]
        a, b: PG parameters

    Returns:
        sigma_z: stabilised-domain noise level (1.0 = perfect)
    """
    eps = 1e-10
    denom = np.maximum(a * x.astype(np.float64) + b + 3.0 / 8.0 * a * a, eps)
    q = (np.maximum(y.astype(np.float64), 0.0) + eps) / denom
    q_valid = q[np.isfinite(q) & (q > 0)]
    if len(q_valid) == 0:
        return 1.0
    return float(np.sqrt(np.clip(np.median(q_valid), 1e-4, 1e4)))


def _extract_tile_stats_robust(
    G1, G2, *,
    signal_mode="grgb",
    tile_size=32,
    huber_delta=1.345,
    winsor_alpha=0.02,
    flat_percentile=70,
    brightness_percentile=(5, 98),
):
    """Extract per-tile robust (mean, variance, flatness) from G1/G2.

    Pipeline per tile: Huber plane subtraction → Winsorized variance →
    low-texture selection via flatness percentile.

    Args:
        G1, G2:              2D green-channel arrays [H, W], float64
        signal_mode:          "grgb" (G1−G2 diff, var/2) or "single_g" (G1 direct)
        tile_size:            tile side length (default 32)
        huber_delta:          Huber loss threshold for plane subtraction
        winsor_alpha:         fraction clipped from each tail before variance
        flat_percentile:      flatness percentile threshold for low-texture selection
        brightness_percentile: (low, high) percentile for tile brightness filter

    Returns:
        dict with keys:
            x_all, y_all:        valid-tile (mean, variance)  [n_valid]
            w_all:               flatness-derived tile weights  [n_valid]
            tile_mean:           all-tile mean brightness       [n_tiles]
            tile_var:            all-tile robust variance       [n_tiles]
            tile_flatness:       all-tile flatness (texture)    [n_tiles]
            n_tiles_h, n_tiles_w: grid dimensions
            n_valid:             number of valid tiles
            total_tiles:         total tiles in grid
            mean_mu, std_mu:     statistics of valid tile means
            flat_threshold:      flatness cutoff value
            brightness_low:      brightness lower cutoff
    """
    H, W = G1.shape
    mean_img = 0.5 * (G1 + G2).astype(np.float64)

    if signal_mode == "single_g":
        diff_img = G1.astype(np.float64)
        var_divisor = 1.0
    elif signal_mode == "hneighbor" or signal_mode == "min":
        # hneighbor: Horizontal adjacent-pixel differences — same row, same
        #   channel → row noise + pixel noise only.  Better on printed media.
        # min: takes the cleaner of hneighbor and Gr−Gb per tile — each
        #   mode's failure case (PRNU vs print texture) is the other's strength.
        if signal_mode == "min":
            diff_img = G1.astype(np.float64) - G2.astype(np.float64)
            var_divisor = 2.0
    else:
        diff_img = G1.astype(np.float64) - G2.astype(np.float64)
        var_divisor = 2.0

    # ── Tile grid ──────────────────────────────────────────────────────
    n_tiles_h = H // tile_size
    n_tiles_w = W // tile_size
    H_crop = n_tiles_h * tile_size
    W_crop = n_tiles_w * tile_size

    mean_img = mean_img[:H_crop, :W_crop]
    if signal_mode == "hneighbor" or signal_mode == "min":
        G1_crop = G1[:H_crop, :W_crop]
        G2_crop = G2[:H_crop, :W_crop]
    if signal_mode == "min":
        diff_img = diff_img[:H_crop, :W_crop]
    elif signal_mode != "hneighbor":
        diff_img = diff_img[:H_crop, :W_crop]

    def _to_tiles(img):
        return (
            img.reshape(n_tiles_h, tile_size, n_tiles_w, tile_size)
            .transpose(0, 2, 1, 3)
            .reshape(-1, tile_size * tile_size)
        )

    mean_tiles = _to_tiles(mean_img)
    if signal_mode == "hneighbor" or signal_mode == "min":
        gr_tiles = _to_tiles(G1_crop)
        gb_tiles = _to_tiles(G2_crop)
    if signal_mode == "min":
        diff_tiles = _to_tiles(diff_img)
    elif signal_mode != "hneighbor":
        diff_tiles = _to_tiles(diff_img)

    N = mean_tiles.shape[0]

    # ── Tile metrics ───────────────────────────────────────────────────
    tile_mean = mean_tiles.mean(axis=1)
    # CoV (coefficient of variation): brightness-normalised texture.
    tile_flatness = mean_tiles.std(axis=1, ddof=1) / (tile_mean + 1e-8)

    tile_var = np.empty(N, dtype=np.float64)
    for t in range(N):
        if signal_mode == "hneighbor" or signal_mode == "min":
            # Horizontal adjacent-pixel variance within each green channel.
            gr = gr_tiles[t].reshape(tile_size, tile_size)
            gb = gb_tiles[t].reshape(tile_size, tile_size)
            h_gr = ((gr[:, 1:] - gr[:, :-1])**2).mean() / 2.0
            h_gb = ((gb[:, 1:] - gb[:, :-1])**2).mean() / 2.0
            hn_var = (h_gr + h_gb) / 2.0
            if signal_mode == "min":
                # Also compute Gr−Gb variance; take the cleaner estimate
                gb_var = ((gr - gb)**2).mean() / 2.0
                tile_var[t] = min(hn_var, gb_var)
            else:
                tile_var[t] = hn_var
        else:
            tile_data = diff_tiles[t].reshape(tile_size, tile_size)
            resid = _huber_plane_subtract(tile_data, delta=huber_delta)
            tile_var[t] = _winsorized_variance(resid.ravel(), alpha=winsor_alpha) / var_divisor

    # ── Low-texture selection ──────────────────────────────────────────
    flat_threshold = np.percentile(tile_flatness, flat_percentile)
    flat_mask = tile_flatness < flat_threshold

    p_low = np.percentile(tile_mean, brightness_percentile[0])
    bright_mask = tile_mean > p_low

    valid_mask = flat_mask & bright_mask

    x_all = tile_mean[valid_mask]
    y_all = tile_var[valid_mask]

    finite_tile = (
        np.isfinite(x_all) & np.isfinite(y_all)
        & (x_all >= 0) & (y_all >= 0)
    )
    x_all = x_all[finite_tile]
    y_all = y_all[finite_tile]
    flatness_f = tile_flatness[valid_mask][finite_tile]

    n_valid = int(len(x_all))
    total_tiles = n_tiles_h * n_tiles_w
    mean_mu = float(x_all.mean()) if n_valid else 0.0
    std_mu = float(x_all.std()) if n_valid else 0.0

    # ── Tile weights (flatness-derived) ────────────────────────────────
    if n_valid > 0:
        flatness_w = 1.0 / (flatness_f + 1e-10)
        flatness_w = flatness_w / flatness_w.max()
    else:
        flatness_w = np.array([])
    w_all = flatness_w

    return {
        "x_all": x_all,
        "y_all": y_all,
        "w_all": w_all,
        "tile_mean": tile_mean,
        "tile_var": tile_var,
        "tile_flatness": tile_flatness,
        "n_tiles_h": n_tiles_h,
        "n_tiles_w": n_tiles_w,
        "n_valid": n_valid,
        "total_tiles": total_tiles,
        "mean_mu": mean_mu,
        "std_mu": std_mu,
        "flat_threshold": float(flat_threshold),
        "brightness_low": float(p_low),
    }


def _fit_pg_log_ols(x, y, w, a_min=1e-6, a_max=1e-1, b_min=1e-10, b_max=5e-3,
                    max_iter=20):
    """Fit PG parameters via Theil–Sen init + log-variance Gauss–Newton.

    Fits  log(y) ≈ log(α·x + σ²)  with provided weights.
    Same algorithm as estimate_noise_params Step 2, extracted for reuse.

    Args:
        x, y:  tile mean and variance arrays [N]
        w:     tile weights [N]
        a_min, a_max, b_min, b_max:  parameter bounds

    Returns:
        (alpha, sigma2): fitted PG parameters
    """
    a, b = _theil_sen_init(x, y)
    a = float(np.clip(a, a_min, a_max))
    b = float(np.clip(b, b_min, b_max))

    eps = 1e-10
    log_y = np.log(np.maximum(y, eps))

    for _ in range(max_iter):
        pred = np.maximum(a * x + b, eps)
        ell = log_y - np.log(pred)
        J_a = x / pred
        J_b = 1.0 / pred
        wa = (w * J_a * J_a).sum()
        wab = (w * J_a * J_b).sum()
        wb = (w * J_b * J_b).sum()
        ra = (w * J_a * ell).sum()
        rb = (w * J_b * ell).sum()
        det = wa * wb - wab * wab
        if abs(det) < 1e-15:
            break
        da = (wb * ra - wab * rb) / det
        db = (wa * rb - wab * ra) / det
        if abs(da) < 1e-8 * abs(a + 1e-10) and abs(db) < 1e-8 * abs(b + 1e-10):
            a, b = float(a + da), float(b + db)
            break
        a = float(np.clip(a + da, a_min, a_max))
        b = float(np.clip(b + db, b_min, b_max))

    return float(np.clip(a, a_min, a_max)), float(np.clip(b, b_min, b_max))


def estimate_noise_params(
    G1,
    G2,
    *,
    signal_mode="grgb",     # "grgb" = G1–G2 diff, "single_g" = G1 direct variance
    tile_size=32,
    min_valid_tiles=10,
    flat_percentile=70,
    brightness_percentile=(5, 98),
    student_nu=3.0,
    irls_max_iter=10,
    huber_delta=1.345,
    winsor_alpha=0.02,
    a_min=1e-6,
    a_max=1e-1,
    b_min=1e-10,
    b_max=5e-3,
    min_mean_range=0.001,
):
    """Estimate Poisson–Gaussian noise parameters (α, σ²) from G1/G2.

    Pipeline:
      1.  Per-tile robust statistics: Huber plane subtraction + Winsorized variance.
      2.  Low-texture tile selection (flatness < flat_percentile).
      3.  Theil–Sen initialisation → log-variance weighted OLS (Gauss–Newton).
      4.  σz computed for diagnostics only (no gate; single fit).

    Args:
        G1, G2:             aligned green planes from the packed RAW image, each [H, W]
        tile_size:           tile side length (default 32)
        min_valid_tiles:     minimum tiles required for reliable estimation
        flat_percentile:     flatness percentile threshold for low-texture selection
        brightness_percentile: (low, high) percentile for tile brightness filter
        student_nu:          Student-t degrees of freedom (3 = Cauchy-like tails)
        irls_max_iter:       max IRLS iterations
        huber_delta:         Huber loss threshold for plane subtraction (MAD units)
        winsor_alpha:        fraction clipped from each tail before variance
        a_min, a_max:        physical bounds on α (shot noise coefficient)
        b_min, b_max:        physical bounds on σ² (read noise variance)
        min_mean_range:      minimum μ_max − μ_min to attempt fitting

    Returns:
        (alpha, sigma2, meta)
    """
    H, W = G1.shape

    # ── Global simple estimators (always useful as fallback) ──────────
    if signal_mode == "single_g":
        # Direct variance of G1 (includes scene content — fair ablation baseline)
        diff_img = G1.astype(np.float64)
        noise_var = float(np.nanvar(diff_img))
    else:
        # Gr–Gb differential (scene content cancelled)
        diff_img = G1.astype(np.float64) - G2.astype(np.float64)
        noise_var = float(np.nanvar(diff_img) / 2.0)
    if not np.isfinite(noise_var) or noise_var <= 0:
        noise_var = 1e-8
    noise_std = float(np.sqrt(max(noise_var, 1e-12)))
    mean_brightness = float(np.nanmean(0.5 * (G1 + G2)))
    mean_brightness = max(mean_brightness, 1e-4)

    alpha_simple = float(np.clip(noise_var / mean_brightness, a_min, a_max))
    sigma2_simple = float(np.clip(noise_var - alpha_simple * mean_brightness, b_min, b_max))

    def _make_meta(reason, reliable=False, **kw):
        m = {
            "reliable": reliable,
            "reason": reason,
            # Backward-compatible aliases
            "n_patches": 0,        # filled later
            "r_squared": 0.0,      # not meaningful for Student-t fit
            "soft_fail": False,    # replaced by sigma_z gate
            "slope_raw": 0.0,      # use a_robust / a_ols
            "intercept_raw": 0.0,  # use b_robust / b_ols
            # New diagnostics — defaults for fallback paths
            "sigma_z": 0.0,
            "sigma_z_robust": 0.0,
            "sigma_z_ols": 0.0,
            "fit_method": "none",
            "a_robust": 0.0,
            "b_robust": 0.0,
            "a_ols": 0.0,
            "b_ols": 0.0,
            "n_tiles": 0,
            "tile_size": tile_size,
            # Classic fields
            "alpha_simple": alpha_simple,
            "sigma2_simple": sigma2_simple,
            "noise_std": noise_std,
            "diff_std": float(np.nanstd(diff_img)),
            "g1_max": float(np.nanmax(G1)) if G1.size else 0.0,
        }
        m.update(kw)
        return m

    # ── Dark scene early-exit ─────────────────────────────────────────
    g1_max = float(G1.max())
    signal_img = 0.5 * (G1 + G2)
    bright_p95 = float(np.percentile(signal_img, 95))

    if g1_max < 0.08 and bright_p95 < 0.03:
        meta = _make_meta("dark_scene_global", reliable=True,
                          alpha=1e-6, sigma2=noise_var)
        return 1e-6, noise_var, meta

    # ── Image too small ───────────────────────────────────────────────
    if H < tile_size or W < tile_size:
        meta = _make_meta("image_too_small")
        return alpha_simple, sigma2_simple, meta

    # ═══════════════════════════════════════════════════════════════════
    # Step 1+2: Extract tile stats → fit PG
    # ═══════════════════════════════════════════════════════════════════

    if signal_mode == "hneighbor" or signal_mode == "min":
        # hneighbor / min mode: bin-stratified median fitting.
        # The bin-stratified MEDIAN is already outlier-robust, so we skip
        # the per-tile flatness filter (flat_percentile=100).
        def _fit_binned_pg(mu_v, var_v, p_high, bright_lo, prefiltered=False):
            """Fit PG on binned medians, excluding saturated tail.
            If prefiltered=True, mu_v/var_v already passed flatness+brightness_lo."""
            if prefiltered:
                mask = mu_v < p_high
                mu_f = mu_v[mask]
                var_f = var_v[mask]
            else:
                mask = (mu_v > bright_lo) & (mu_v < p_high)
                mu_f = mu_v[mask]
                var_f = var_v[mask]
            if len(mu_f) < 30:
                return None, None, None, None
            N_BINS = 10
            edges = np.percentile(mu_f, np.linspace(0, 100, N_BINS + 1))
            bm, bv = [], []
            for b in range(N_BINS):
                in_bin = (mu_f >= edges[b]) & (mu_f < edges[b + 1])
                if in_bin.sum() < 5:
                    continue
                bm.append(np.median(mu_f[in_bin]))
                bv.append(np.median(var_f[in_bin]))
            bm = np.array(bm, dtype=np.float64)
            bv = np.array(bv, dtype=np.float64)
            while len(bm) >= 4 and bv[-1] < 0.5 * bv[-2]:
                bm, bv = bm[:-1], bv[:-1]
            if len(bm) < 3:
                return None, None, None, None
            A = np.stack([bm, np.ones_like(bm)], axis=1)
            sol = np.linalg.lstsq(A, bv, rcond=None)[0]
            a_fit = float(np.clip(sol[0], a_min, a_max))
            s_fit = float(np.clip(sol[1], b_min, b_max))
            sz = _compute_sigma_z(bm, bv, a_fit, s_fit)
            return a_fit, s_fit, bm, bv

        # Run on hneighbor-only tiles.
        # Use tile_size=16: smaller tiles are more likely to fall entirely
        # inside a colourchecker patch, reducing edge contamination.
        # flat_percentile=70 excludes the 30% highest-CoV tiles.
        _ts = 16  # smaller tiles = fewer edge-crossing tiles
        stats = _extract_tile_stats_robust(
            G1, G2, signal_mode="hneighbor",
            tile_size=_ts, huber_delta=huber_delta,
            winsor_alpha=winsor_alpha, flat_percentile=70,
            brightness_percentile=brightness_percentile,
        )
        p_hi = np.percentile(stats["tile_mean"], brightness_percentile[1])
        a_hn, s_hn, bm_hn, bv_hn = _fit_binned_pg(
            stats["x_all"], stats["y_all"], p_hi, stats["brightness_low"], prefiltered=True)

        if signal_mode == "min":
            # Also run on Gr-Gb tiles
            stats_gb = _extract_tile_stats_robust(
                G1, G2, signal_mode="grgb",
                tile_size=_ts, huber_delta=huber_delta,
                winsor_alpha=winsor_alpha, flat_percentile=70,
                brightness_percentile=brightness_percentile,
            )
            a_gb, s_gb, bm_gb, bv_gb = _fit_binned_pg(
                stats_gb["x_all"], stats_gb["y_all"], p_hi, stats_gb["brightness_low"], prefiltered=True)

            # Three-candidate gate: hneighbor, Gr−Gb, and simple global
            # estimator.  The simple estimator uses whole-image variance
            # with zero spatial assumptions — it is the fallback when
            # both tile-based modes are contaminated (over- or under-).
            candidates = []
            if a_hn is not None:
                sz_hn = _compute_sigma_z(bm_hn, bv_hn, a_hn, s_hn)
                candidates.append((a_hn, s_hn, bm_hn, bv_hn, sz_hn, "hn"))
            if a_gb is not None:
                sz_gb = _compute_sigma_z(bm_gb, bv_gb, a_gb, s_gb)
                candidates.append((a_gb, s_gb, bm_gb, bv_gb, sz_gb, "gb"))
            # Simple global estimator
            a_simple_fit = float(np.clip(alpha_simple, a_min, a_max))
            s_simple_fit = float(np.clip(sigma2_simple, b_min, b_max))
            _ref_mu = bm_hn if len(bm_hn) > len(bm_gb) else bm_gb
            _ref_var = bv_hn if len(bm_hn) > len(bm_gb) else bv_gb
            sz_simple = _compute_sigma_z(_ref_mu, _ref_var if len(_ref_var)>0 else _ref_mu,
                                         a_simple_fit, s_simple_fit)
            candidates.append((a_simple_fit, s_simple_fit, _ref_mu,
                               _ref_var if len(_ref_var)>0 else _ref_mu,
                               sz_simple, "simple"))

            # Pick best by |log σz|
            best = min(candidates, key=lambda c: abs(np.log(c[4])) if c[4] > 0 else 999)
            alpha_out, sigma2_out = best[0], best[1]
            x_all, y_all = best[2], best[3]
        elif a_hn is not None:
            alpha_out, sigma2_out = a_hn, s_hn
            x_all, y_all = bm_hn, bv_hn
        elif a_gb is not None:
            alpha_out, sigma2_out = a_gb, s_gb
            x_all, y_all = bm_gb, bv_gb
        else:
            alpha_out = alpha_simple
            sigma2_out = sigma2_simple
            x_all = np.array([])
            y_all = np.array([])

        w_valid = np.ones_like(x_all) / len(x_all) if len(x_all) > 0 else np.array([])
        n_valid = len(x_all)
        total_tiles = int(stats.get("total_tiles", 0))
    else:
        stats = _extract_tile_stats_robust(
            G1, G2,
            signal_mode=signal_mode,
            tile_size=tile_size,
            huber_delta=huber_delta,
            winsor_alpha=winsor_alpha,
            flat_percentile=flat_percentile,
            brightness_percentile=brightness_percentile,
        )
        x_all = stats["x_all"]
        y_all = stats["y_all"]
        w_valid = stats["w_all"]
        n_valid = stats["n_valid"]
        total_tiles = stats["total_tiles"]

    mean_mu = float(x_all.mean()) if n_valid else 0.0
    std_mu = float(x_all.std()) if n_valid else 0.0
    flat_threshold = stats.get("flat_threshold", 0.0)

    if n_valid < min_valid_tiles:
        meta = _make_meta("too_few_tiles", n_tiles=n_valid,
                          mean_range=[float(x_all.min()) if n_valid else 0,
                                      float(x_all.max()) if n_valid else 0])
        return alpha_simple, sigma2_simple, meta

    mean_range = float(x_all.max() - x_all.min())
    if mean_range < min_mean_range:
        meta = _make_meta("mean_range_too_narrow", n_tiles=n_valid,
                          mean_range=[float(x_all.min()), float(x_all.max())])
        return alpha_simple, sigma2_simple, meta

    if signal_mode == "hneighbor" or signal_mode == "min":
        # Already fitted via simple OLS on bin medians above
        pass
    else:
        alpha_out, sigma2_out = _fit_pg_log_ols(
            x_all, y_all, w_valid,
            a_min=a_min, a_max=a_max, b_min=b_min, b_max=b_max,
        )

    # ── Handle soft-fail (negative intercept) ─────────────────────────
    #   σ² < 0 is physically impossible; σ²=0 confirmed by S6 CSV ground truth.
    if sigma2_out < 0:
        sigma2_out = 0.0

    # ── Compute σz for diagnostics ────────────────────────────────────
    sz = _compute_sigma_z(x_all, y_all, alpha_out, sigma2_out)

    # ── σz self-calibration ───────────────────────────────────────────
    # If VST output is not ~N(0,1), the parameters are off.  Since shot
    # noise dominates the PG model at typical brightnesses, σz measures
    # the multiplicative bias: α_over ≈ 1/σz².  We apply a first-order
    # correction and keep it if σz improves.
    if not (0.85 <= sz <= 1.18) and alpha_out > 1e-8 and n_valid >= 3:
        scale = sz * sz  # σz² correction
        a_cal = float(np.clip(alpha_out * scale, a_min, a_max))
        s_cal = float(np.clip(sigma2_out * scale, b_min, b_max))
        sz_cal = _compute_sigma_z(x_all, y_all, a_cal, s_cal)
        if abs(np.log(sz_cal)) < abs(np.log(sz)):
            alpha_out, sigma2_out, sz = a_cal, s_cal, sz_cal

    # ── Reliability ───────────────────────────────────────────────────
    reliable = (
        sz >= 0.5 and sz <= 2.0
        and alpha_out >= a_min and alpha_out <= a_max * 0.9
    )

    reason = "ok" if reliable else "sigma_z_out_of_range"

    meta = _make_meta(
        reason, reliable=reliable,
        alpha=alpha_out,
        sigma2=sigma2_out,
        n_tiles=n_valid,
        n_patches=n_valid,
        r_squared=0.0,
        slope_raw=float(alpha_out),
        intercept_raw=float(sigma2_out),
        fit_method="log_ols",
        sigma_z=float(sz),
        sigma_z_robust=float(sz),     # backward compat
        sigma_z_ols=float(sz),         # backward compat
        a_robust=float(alpha_out),
        b_robust=float(sigma2_out),
        a_ols=float(alpha_out),
        b_ols=float(sigma2_out),
        mean_range=[float(x_all.min()), float(x_all.max())],
        flat_threshold=float(flat_threshold),
        tile_size=tile_size,
        total_tiles=total_tiles,
        mean_mu=mean_mu,
        std_mu=std_mu,
    )

    if not reliable:
        meta["alpha"] = alpha_simple
        meta["sigma2"] = sigma2_simple
        return alpha_simple, sigma2_simple, meta

    return alpha_out, sigma2_out, meta


def fuse_pg_image_local(
    G1, G2, alpha_img, sigma2_img, *,
    signal_mode="grgb",
    tile_size=32,
    gamma=0.0,
    flat_percentile=70,
    brightness_percentile=(5, 98),
    huber_delta=1.345,
    winsor_alpha=0.02,
    a_min=1e-6, a_max=1e-1,
    b_min=1e-10, b_max=5e-3,
    min_mean_range=0.001,
    min_valid_tiles=10,
    bic_scale=1.0,
):
    """BMA fusion of the whole-image PG model with this patch's own PG fit.

    Both candidates are 2-parameter PG lines (var = α·μ + σ²) evaluated on
    the SAME valid tile points of G1/G2 (one inference patch), so the BIC
    complexity terms cancel:

        ΔBIC = n·log(RSS_l / RSS_g)
        λ    = σ(−ΔBIC/2 + γ)      # λ = posterior weight of the LOCAL model

    RSS is the weighted log-variance residual — the same objective
    _fit_pg_log_ols minimises — so the comparison matches how both
    parameter sets were fitted.

    Degenerate patches (dark, too small, too few / too narrow tiles) fall
    back to the whole-image parameters with λ = 0.

    Args:
        G1, G2:      green channels of ONE patch [H, W], float
        alpha_img:   whole-image shot noise coefficient
        sigma2_img:  whole-image read noise variance
        gamma:       prior log-odds for the patch fit (positive values increase its weight)
        bic_scale:   multiplies ΔBIC (default 1.0; <1 yields a smoother λ)

    Returns:
        (alpha, sigma2, diag)
    """
    G1 = np.asarray(G1, dtype=np.float64)
    G2 = np.asarray(G2, dtype=np.float64)
    H, W = G1.shape

    # Whole-image model, clipped to the same physical bounds as the local
    # fit so the residual comparison is not tilted by out-of-range values.
    a_g = float(np.clip(alpha_img, a_min, a_max))
    s_g = float(np.clip(sigma2_img, b_min, b_max))

    def _fallback(reason, n_valid=0, n_tiles_h=0, n_tiles_w=0):
        return a_g, s_g, {
            "alpha_img": a_g, "sigma2_img": s_g,
            "alpha_img_raw": float(alpha_img),
            "sigma2_img_raw": float(sigma2_img),
            "alpha_local": a_g, "sigma2_local": s_g,
            "sigma_z_local": float("nan"),
            "rss_g": float("nan"), "rss_l": float("nan"),
            "rss_g_frac": float("nan"), "rss_l_frac": float("nan"),
            "r2_g": float("nan"), "r2_l": float("nan"),
            "delta_bic": float("nan"), "lam": 0.0, "gamma": gamma,
            "n_valid": int(n_valid),
            "n_tiles_h": int(n_tiles_h), "n_tiles_w": int(n_tiles_w),
            "reason": reason,
        }

    # ── Degenerate-input guards (same reasons as estimate_noise_params_adaptive)
    if H < tile_size or W < tile_size:
        return _fallback("image_too_small")

    signal_img = 0.5 * (G1 + G2)
    if float(G1.max()) < 0.08 and float(np.percentile(signal_img, 95)) < 0.03:
        return _fallback("dark_scene")

    # ── Tile statistics + patch-local fit ──────────────────────────────
    stats = _extract_tile_stats_robust(
        G1, G2,
        signal_mode=signal_mode,
        tile_size=tile_size,
        huber_delta=huber_delta,
        winsor_alpha=winsor_alpha,
        flat_percentile=flat_percentile,
        brightness_percentile=brightness_percentile,
    )
    x_all = stats["x_all"]
    y_all = stats["y_all"]
    w_all = stats["w_all"]
    n_valid = int(stats["n_valid"])
    n_tiles_h = int(stats["n_tiles_h"])
    n_tiles_w = int(stats["n_tiles_w"])

    if n_valid < min_valid_tiles:
        return _fallback("too_few_tiles", n_valid, n_tiles_h, n_tiles_w)
    if float(x_all.max() - x_all.min()) < min_mean_range:
        return _fallback("mean_range_too_narrow", n_valid, n_tiles_h, n_tiles_w)

    alpha_local, sigma2_local = _fit_pg_log_ols(
        x_all, y_all, w_all,
        a_min=a_min, a_max=a_max, b_min=b_min, b_max=b_max,
    )

    # Same σz self-calibration as estimate_noise_params (see its "σz
    # self-calibration" block), so the local candidate is exactly what
    # fusion_mode="local" would have used on this patch.
    sz_local = _compute_sigma_z(x_all, y_all, alpha_local, sigma2_local)
    if not (0.85 <= sz_local <= 1.18) and alpha_local > 1e-8 and n_valid >= 3:
        scale = sz_local * sz_local
        a_cal = float(np.clip(alpha_local * scale, a_min, a_max))
        s_cal = float(np.clip(sigma2_local * scale, b_min, b_max))
        sz_cal = _compute_sigma_z(x_all, y_all, a_cal, s_cal)
        if abs(np.log(sz_cal)) < abs(np.log(sz_local)):
            alpha_local, sigma2_local, sz_local = a_cal, s_cal, sz_cal

    # ── Weighted log-variance RSS for both models ──────────────────────
    eps = 1e-10
    log_y = np.log(np.maximum(y_all, eps))

    def _logvar_rss(a, b):
        pred = np.maximum(a * x_all + b, eps)
        return float((w_all * (log_y - np.log(pred)) ** 2).sum())

    rss_l = _logvar_rss(alpha_local, sigma2_local)
    rss_g = _logvar_rss(a_g, s_g)

    log_y_mean = float(np.average(log_y, weights=w_all))
    ss_tot = float((w_all * (log_y - log_y_mean) ** 2).sum())
    eps_rss = max(ss_tot, 1e-15) * 1e-15
    rss_l = max(rss_l, eps_rss)
    rss_g = max(rss_g, eps_rss)

    # ── BIC comparison (k_l = k_g = 2 ⇒ complexity term vanishes) ──────
    delta_bic = (float(bic_scale) * n_valid
                 * math.log(max(rss_l / rss_g, 1e-10)))

    # BMA posterior weight (numerically stable sigmoid; exp(700) ≈ float64 max)
    exp_arg = delta_bic / 2.0 - gamma
    if exp_arg > 700.0:
        lam = 0.0
    elif exp_arg < -700.0:
        lam = 1.0
    else:
        lam = float(1.0 / (1.0 + math.exp(exp_arg)))
    lam = float(np.clip(lam, 0.0, 1.0))

    # ── Fuse ───────────────────────────────────────────────────────────
    alpha = lam * alpha_local + (1.0 - lam) * a_g
    sigma2 = lam * sigma2_local + (1.0 - lam) * s_g
    alpha = float(np.clip(alpha, a_min, a_max))
    sigma2 = float(np.clip(sigma2, b_min, b_max))

    # Linear-space R² kept for display only — BIC uses the log-var RSS.
    def _linear_r2(a, b):
        y_mean = float(np.average(y_all, weights=w_all))
        ss = float((w_all * (y_all - y_mean) ** 2).sum())
        if ss < 1e-15:
            return 0.0
        res = float((w_all * (y_all - (a * x_all + b)) ** 2).sum())
        return float(1.0 - res / ss)

    diag = {
        "alpha_img": a_g,
        "sigma2_img": s_g,
        "alpha_img_raw": float(alpha_img),
        "sigma2_img_raw": float(sigma2_img),
        "alpha_local": float(alpha_local),
        "sigma2_local": float(sigma2_local),
        "sigma_z_local": float(sz_local),
        "rss_g": rss_g, "rss_l": rss_l,
        "rss_g_frac": rss_g / max(ss_tot, 1e-15),
        "rss_l_frac": rss_l / max(ss_tot, 1e-15),
        "r2_g": _linear_r2(a_g, s_g),
        "r2_l": _linear_r2(alpha_local, sigma2_local),
        "delta_bic": delta_bic,
        "lam": lam,
        "gamma": gamma,
        "bic_scale": float(bic_scale),
        "n_valid": n_valid,
        "n_tiles_h": n_tiles_h,
        "n_tiles_w": n_tiles_w,
        "reason": "ok",
    }
    return alpha, sigma2, diag


def estimate_image_noise(packed):
    """Initialize the two TTA parameters from the full-frame Gr and Gb planes."""
    green_r = packed[:, :, 1].astype(np.float64)
    green_b = packed[:, :, 2].astype(np.float64)
    alpha, sigma2, _ = estimate_noise_params(green_r, green_b)
    return float(np.clip(alpha, ALPHA_MIN, ALPHA_MAX)), float(np.clip(sigma2, SIGMA2_MIN, SIGMA2_MAX))
