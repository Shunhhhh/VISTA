"""Bayer mosaics, packed RGGB arrays and RGB-like tensor views."""

import numpy as np
import torch


def normalize_bayer_pattern(raw, pattern):
    """Normalize any Bayer pattern to 'rggb' via flips.

    All transforms are self-inverse (fliplr ∘ fliplr = id, rot180 ∘ rot180 = id),
    so denormalizing back to the original pattern uses the SAME transform.

    Mapping:
      rggb → no change
      grbg → fliplr  (S6 camera)
      bggr → rot180  (GP, N6, G4 cameras)
      gbrg → flipud  (unused, included for completeness)
    """
    pattern = pattern.lower()
    # Crop to even dimensions first — flips only preserve the 2×2 Bayer
    # phase when H and W are even.  For odd-sized inputs, fliplr/flipud
    # break the RGGB pattern (e.g. gbrg + flipud → still gbrg).
    H, W = raw.shape[0], raw.shape[1]
    He, We = H // 2 * 2, W // 2 * 2
    raw = raw[:He, :We]
    if pattern == "rggb":
        return raw, "rggb"
    elif pattern == "grbg":
        return np.fliplr(raw), "rggb"
    elif pattern == "bggr":
        # 180° rotation = flipud + fliplr
        return np.flipud(np.fliplr(raw)), "rggb"
    elif pattern == "gbrg":
        return np.flipud(raw), "rggb"
    else:
        raise ValueError(f"Unknown bayer pattern: {pattern}")


def denormalize_bayer_pattern(raw, original_pattern):
    """Reverse normalize_bayer_pattern: RGGB → original Bayer pattern via flips."""
    mosaic, _ = normalize_bayer_pattern(raw, original_pattern)
    return mosaic


def unpack_rggb(packed):
    """[H/2, W/2, 4] → RGGB Bayer [H, W]."""
    Hh, Wh = packed.shape[:2]
    H, W = Hh * 2, Wh * 2
    raw = np.zeros((H, W), dtype=np.float32)
    raw[0::2, 0::2] = packed[:, :, 0]
    raw[0::2, 1::2] = packed[:, :, 1]
    raw[1::2, 0::2] = packed[:, :, 2]
    raw[1::2, 1::2] = packed[:, :, 3]
    return raw


def pattern_to_cfa(pattern):
    mapping = {'R': 0, 'G': 1, 'B': 2}
    pattern = pattern.upper()
    if pattern not in ['RGGB', 'BGGR', 'GRBG', 'GBRG']:
        raise ValueError(f'Unsupported Bayer pattern: {pattern}')
    return [mapping[ch] for ch in pattern]


def cfa_to_pattern(cfa):
    names = ['R', 'G', 'B']
    return ''.join(names[int(i)] for i in cfa)


def is_valid_cfa(cfa):
    return cfa is not None and len(cfa) == 4 and all(int(i) in [0, 1, 2] for i in cfa)


def pack_raw(img: np.ndarray, pattern: str = "rggb") -> np.ndarray:
    """Pack Bayer RAW → [H/2, W/2, 4] (R, Gr, Gb, B)."""
    p = pattern.lower()
    if p == "rggb":
        R, Gr = img[0::2, 0::2], img[0::2, 1::2]
        Gb, B  = img[1::2, 0::2], img[1::2, 1::2]
    elif p == "bggr":
        B, Gb = img[0::2, 0::2], img[0::2, 1::2]
        Gr, R = img[1::2, 0::2], img[1::2, 1::2]
    elif p == "grbg":
        Gr, R = img[0::2, 0::2], img[0::2, 1::2]
        B, Gb = img[1::2, 0::2], img[1::2, 1::2]
    else:
        raise ValueError(f"Unknown pattern: {p}")
    return np.stack([R, Gr, Gb, B], axis=-1).astype(np.float32)


def split_views(packed):
    """Return the Gr and Gb views of a [B, 4, H, W] tensor."""
    return packed[:, [0, 1, 3]], packed[:, [0, 2, 3]]


def merge_views(first, second):
    """Average the shared red and blue predictions and retain both green planes."""
    red = (first[:, 0:1] + second[:, 0:1]) / 2
    blue = (first[:, 2:3] + second[:, 2:3]) / 2
    return torch.cat((red, first[:, 1:2], second[:, 1:2], blue), dim=1)
