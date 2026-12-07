"""Render native Bayer data for SIDD RGB previews."""

import os

import cv2
import numpy as np
import scipy.io as sio
from PIL import Image

from .bayer import denormalize_bayer_pattern, unpack_rggb, pattern_to_cfa


XYZ2SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                     [-0.9692660, 1.8760108, 0.0415560],
                     [0.0556434, -0.2040259, 1.0572252]], dtype=np.float32)


def raw_isp(denoised_raw, meta, pattern, final_channel_order='rgb', apply_ccm=True,
            return_linear=False):
    bl = meta['black_level']
    wl = meta['white_level']
    as_shot = meta['as_shot_neutral']
    cfa = pattern_to_cfa(pattern)

    raw = denoised_raw.astype(np.float32).copy()

    if np.nanmax(raw) <= 1.5:
        raw = np.clip(raw, 0.0, 1.0)
    else:
        bl_arr = np.asarray(bl, dtype=np.float32)
        if bl_arr.ndim == 1 and bl_arr.size == 4:
            bl_map = np.zeros_like(raw)
            idx2by2 = [[0, 0], [0, 1], [1, 0], [1, 1]]
            for i, (dy, dx) in enumerate(idx2by2):
                bl_map[dy::2, dx::2] = bl_arr[i]
            raw = (raw - bl_map) / np.maximum(wl - bl_map, 1e-10)
        else:
            bl_val = float(bl_arr.flat[0]) if bl_arr.size >= 1 else float(bl_arr)
            raw = (raw - bl_val) / max(wl - bl_val, 1e-10)
        raw = np.clip(raw, 0.0, 1.0)

    idx2by2 = [[0, 0], [0, 1], [1, 0], [1, 1]]
    for i, (dy, dx) in enumerate(idx2by2):
        raw[dy::2, dx::2] /= as_shot[cfa[i]]
    raw = np.clip(raw, 0.0, 1.0)

    cfa_to_code = {
        (0, 1, 1, 2): cv2.COLOR_BAYER_BG2RGB,
        (2, 1, 1, 0): cv2.COLOR_BAYER_RG2RGB,
        (1, 0, 2, 1): cv2.COLOR_BAYER_GB2RGB,
        (1, 2, 0, 1): cv2.COLOR_BAYER_GR2RGB,
    }
    code = cfa_to_code[tuple(cfa)]
    bayer = (raw * 65535).astype(np.uint16)
    rgb = cv2.cvtColor(bayer, code).astype(np.float32) / 65535.0
    if not apply_ccm:
        if final_channel_order.lower() == 'bgr':
            rgb = rgb[..., ::-1]
        if return_linear:
            return np.clip(rgb, 0.0, 1.0)
        return np.power(np.clip(rgb, 0.0, 1.0), 1.0 / 2.2)

    cm_raw = meta['color_matrix_1']
    if cm_raw is None:
        raise RuntimeError('ColorMatrix1 not found in metadata!')
    xyz2cam = np.asarray(cm_raw, dtype=np.float32).reshape(3, 3)
    xyz2cam = xyz2cam / xyz2cam.sum(axis=1, keepdims=True)
    cam2xyz = np.linalg.inv(xyz2cam)
    xyz2srgb_norm = XYZ2SRGB / XYZ2SRGB.sum(axis=1, keepdims=True)
    C = xyz2srgb_norm @ cam2xyz

    rgb = np.clip(rgb.reshape(-1, 3) @ C.T, 0.0, 1.0).reshape(rgb.shape[0], rgb.shape[1], 3)
    if final_channel_order.lower() == 'bgr':
        rgb = rgb[..., ::-1]

    if return_linear:
        return rgb
    return np.power(rgb, 1.0 / 2.2)


# A single run typically applies the same lookup table to every preview.
_TONE_CURVE_CACHE = {}


def load_tone_curve(path):
    """Reference SIDD camera-pipeline tone curve (gamma-encoded domain)."""
    if path not in _TONE_CURVE_CACHE:
        curve = sio.loadmat(path)["tc"].squeeze().astype(np.float32)
        _TONE_CURVE_CACHE[path] = curve
    return _TONE_CURVE_CACHE[path]


def apply_tone_curve(rgb, path):
    """Apply the reference tone curve to a gamma-encoded RGB image."""
    tc = load_tone_curve(path)
    x = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    idx = np.round(x * (len(tc) - 1)).astype(np.int32)
    return tc[idx]


def save_image(img, path):
    Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8)).save(path)


def save_previews(vis_dir, camera, pattern, meta, packed_noisy, denoised_packed,
                  raw_gt, dir_basename, img_basename, tone_curve=None):
    """Render the noisy, denoised and optional reference views with the same ISP."""
    vis_cam_dir = os.path.join(vis_dir, camera)
    os.makedirs(vis_cam_dir, exist_ok=True)

    isp_kwargs = {'final_channel_order': 'bgr'} if camera.upper() == 'S6' else {}

    def _tone(image):
        return apply_tone_curve(image, tone_curve) if tone_curve else image

    # Denoised: unpack RGGB → denormalize to native → ISP.
    denoised_bayer = unpack_rggb(denoised_packed)
    denoised_native = denormalize_bayer_pattern(denoised_bayer, pattern)
    rgb_linear = raw_isp(denoised_native, meta, pattern,
                         return_linear=True, **isp_kwargs)
    rgb = _tone(np.power(np.clip(rgb_linear, 0.0, 1.0), 1.0 / 2.2))

    noisy_native = denormalize_bayer_pattern(
        unpack_rggb(packed_noisy), pattern)
    rgb_noisy_linear = raw_isp(noisy_native, meta, pattern,
                               return_linear=True, **isp_kwargs)
    rgb_noisy = _tone(np.power(np.clip(rgb_noisy_linear, 0.0, 1.0), 1.0 / 2.2))

    rgb_gt = None
    if raw_gt is not None:
        H_v, W_v = denoised_native.shape
        rgb_gt_linear = raw_isp(raw_gt[:H_v, :W_v], meta, pattern,
                                return_linear=True, **isp_kwargs)
        rgb_gt = _tone(np.power(np.clip(rgb_gt_linear, 0.0, 1.0), 1.0 / 2.2))

    save_image(rgb, os.path.join(vis_cam_dir,
               f'{dir_basename}_{img_basename}_denoised_RGB.png'))
    save_image(rgb_noisy, os.path.join(vis_cam_dir,
               f'{dir_basename}_{img_basename}_noisy_RGB.png'))
    if rgb_gt is not None:
        save_image(rgb_gt, os.path.join(vis_cam_dir,
                   f'{dir_basename}_{img_basename}_GT_RGB.png'))
