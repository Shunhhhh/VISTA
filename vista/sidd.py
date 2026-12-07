"""SIDD scene selection, RAW file loading and camera metadata."""

import os
import re
from pathlib import Path

import h5py
import numpy as np
import scipy.io as sio

from .bayer import normalize_bayer_pattern, pack_raw, cfa_to_pattern, is_valid_cfa


TRAIN_SCENES = {1, 2, 8}

CAMERA_BAYER = {
    "GP": "bggr", "IP": "rggb", "S6": "grbg",
    "N6": "bggr", "G4": "bggr",
}


def scene_id_from_path(path: str) -> int:
    parent = os.path.basename(os.path.dirname(os.path.normpath(path)))
    m = re.match(r"^\d{4}_(\d{3})_", parent)
    return int(m.group(1)) if m else -1


def parse_camera(scene_dir: str) -> str:
    name = os.path.basename(scene_dir)
    for part in name.split("_"):
        if part in CAMERA_BAYER:
            return part
    raise ValueError(f"Cannot parse camera from: {name}")


def parse_iso(scene_dir: str) -> int:
    parts = os.path.basename(scene_dir).split("_")
    try:
        return int(parts[3])
    except (ValueError, IndexError):
        return 1600


def read_sidd_metadata(meta_path, asn_order='swapped'):
    try:
        mat = sio.loadmat(meta_path)
        meta = mat['metadata'][0, 0]
    except NotImplementedError:
        with h5py.File(meta_path, 'r') as f:
            meta = f['metadata']

    if 'SubIFDs' in meta.dtype.names and meta['SubIFDs'].size > 0:
        sub_ifd = meta['SubIFDs'][0, 0][0, 0]
    else:
        sub_ifd = meta

    def _get_from(ifd, name, default=None):
        if name not in ifd.dtype.names:
            return default
        v = ifd[name]
        if v is None or v.size == 0:
            return default
        v = v.flatten()
        if len(v) == 1:
            return float(v[0].item() if hasattr(v[0], 'item') else v[0])
        return [float(x.item() if hasattr(x, 'item') else x) for x in v]

    as_shot = _get_from(meta, 'AsShotNeutral', [1.0, 1.0, 1.0])
    as_shot = np.asarray(as_shot, dtype=np.float32).flatten()
    if as_shot.size == 3 and asn_order == 'swapped':
        # Historic behaviour (R/B gains swapped). 'spec' keeps CFA-plane
        # order, matching simple-camera-pipeline's white_balance().
        as_shot = as_shot[[2, 1, 0]]

    cm1 = _get_from(meta, 'ColorMatrix1', None)
    color_matrix_1 = np.asarray(cm1, dtype=np.float32).flatten() if cm1 is not None else None

    bl_raw = None
    for src_name, src in [('sub_ifd', sub_ifd), ('meta', meta)]:
        for key in ['BlackLevel', 'Image BlackLevel', 'Image Tag 0xC61A',
                    'Image Tag 50714', 'SensorBlackLevel']:
            bl_raw = _get_from(src, key, None)
            if bl_raw is not None:
                break
        if bl_raw is not None:
            break
    if bl_raw is None:
        bl_raw = 0
    bl = np.asarray(bl_raw, dtype=np.float32)
    if bl.ndim == 1 and bl.size == 4:
        black_level = list(bl)
    else:
        black_level = float(bl.flat[0]) if bl.size >= 1 else 0.0

    white_level = float(_get_from(sub_ifd, 'WhiteLevel',
                                  _get_from(meta, 'WhiteLevel', 4095)))

    cfa_raw = _get_from(meta, 'CFAPattern', None)
    cfa_from_field = [int(x) for x in np.asarray(cfa_raw).flatten()] if cfa_raw is not None else None
    cfa_pattern = None

    if 'UnknownTags' in meta.dtype.names:
        try:
            unknown_tags = meta['UnknownTags']
            if unknown_tags.size > 1:
                candidate = [int(x) for x in np.asarray(unknown_tags[1][0][-1][0]).flatten()]
                if is_valid_cfa(candidate):
                    cfa_pattern = candidate
        except Exception:
            cfa_pattern = None
    if cfa_pattern is None and 'SubIFDs' in meta.dtype.names:
        try:
            unknown_tags = meta['SubIFDs'][0][0]['UnknownTags']
            candidate = [int(x) for x in np.asarray(unknown_tags[0][0][1][0][-1][0]).flatten()]
            if is_valid_cfa(candidate):
                cfa_pattern = candidate
        except Exception:
            cfa_pattern = None
    if cfa_pattern is None and is_valid_cfa(cfa_from_field):
        cfa_pattern = cfa_from_field
    if cfa_pattern is None:
        cfa_pattern = [0, 1, 1, 2]

    return {
        'as_shot_neutral': as_shot,
        'color_matrix_1': color_matrix_1,
        'black_level': black_level,
        'white_level': white_level,
        'cfa_pattern': cfa_pattern,
        'pattern': cfa_to_pattern(cfa_pattern),
    }


def read_raw(path):
    with h5py.File(path, "r") as raw:
        return np.array(raw["x"], dtype=np.float32)


def pack_camera_raw(raw, pattern):
    normalized, _ = normalize_bayer_pattern(raw, pattern)
    return pack_raw(normalized)


def find_scenes(data_dir, scene_list, cameras, max_scenes):
    """Return noisy frames in split order, or scan held-out scenes by filename."""
    camera_filter = {name.upper() for name in cameras} if cameras else None

    def noisy_files(directory, recursive=False):
        prefix = "**/" if recursive else ""
        paths = Path(directory).glob(prefix + "*NOISY*")
        return sorted(path for path in paths if path.suffix.lower() == ".mat")

    if scene_list:
        print(f"[Data] scene list from: {scene_list}")
        lines = Path(scene_list).read_text(encoding="utf-8-sig").splitlines()
        # Absolute entries remain valid; scene names alone are portable across machines.
        directories = dict.fromkeys(Path(data_dir) / line.strip() for line in lines if line.strip())
        images = (path for directory in directories for path in noisy_files(directory))
    else:
        print(f"[Data] scanning {data_dir} for held-out scenes")
        images = noisy_files(data_dir, recursive=True)

    entries = []
    for path in images:
        if not scene_list and scene_id_from_path(path) in {-1, *TRAIN_SCENES}:
            continue
        directory = str(path.parent)
        try:
            camera = parse_camera(directory)
        except ValueError:
            continue
        if camera_filter and camera not in camera_filter:
            continue
        entries.append((str(path), directory, camera, parse_iso(directory)))
    if max_scenes:
        entries = entries[:max_scenes]
    print(f"[Data] {len(entries)} test images")
    return entries
