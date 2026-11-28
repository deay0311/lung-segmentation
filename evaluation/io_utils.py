"""Validate split entries and load PNGs using Unicode-safe filesystem paths."""

import ntpath
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np


def reserved_filename(name):
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def read_split(path, expected_count):
    if expected_count < 1:
        raise ValueError(f"expected count must be positive; got {expected_count}")
    names = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        name = line.strip()
        if (not name or any(char in name for char in '/\\:*?"<>|')
                or any(ord(char) < 32 for char in name)
                or reserved_filename(name) or Path(name).suffix.lower() != ".png"):
            raise ValueError(f"{path}, line {number}: expected a plain PNG filename; got {line!r}")
        if name.casefold() in seen:
            raise ValueError(f"{path}, line {number}: duplicate filename {name!r}")
        names.append(name)
        seen.add(name.casefold())
    if len(names) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} filenames; got {len(names)}")
    return names


def matched_paths(directory, names):
    entries = {path.name: path for path in directory.iterdir()}
    paths = []
    for name in names:
        path = entries.get(name)
        if path is None or not path.is_file():
            raise ValueError(f"{directory / name}: required file missing; check exact filename and case")
        paths.append(path)
    return paths


def load_png(path, shape):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{path}: invalid PNG signature; supply a valid PNG")
    if len(data) < 33 or data[12:16] != b"IHDR":
        raise ValueError(f"{path}: invalid PNG header")
    bit_depth, color_type = data[24:26]
    if (bit_depth, color_type) != (8, 0):
        raise ValueError(f"{path}: expected an 8-bit grayscale PNG; "
                         f"got bit depth={bit_depth}, PNG color type={color_type}")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"{path}: could not decode PNG") from exc
    if image is None:
        raise ValueError(f"{path}: could not decode PNG")
    if image.shape != shape or image.dtype != np.uint8:
        raise ValueError(f"{path}: expected single-channel uint8 PNG with shape {shape}; "
                         f"got shape={image.shape}, dtype={image.dtype}")
    return image


def save_png(path, image):
    try:
        success, encoded = cv2.imencode(".png", image)
    except cv2.error as exc:
        raise OSError(f"{path}: PNG encoding failed") from exc
    if not success:
        raise OSError(f"{path}: PNG encoding failed")
    path.write_bytes(encoded.tobytes())
