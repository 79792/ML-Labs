"""Input schema, preprocessing and validation (shared by the API, tests and monitoring)."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "lab10" / "config.json"


def load_config(path=None):
    path = Path(path or os.environ.get("MODEL_CONFIG", DEFAULT_CONFIG))
    if not path.is_absolute():
        path = ROOT / path
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_root"] = str(ROOT)
    return cfg


class InputError(ValueError):
    """Bad request input: becomes an HTTP 400."""


def valid_range(cfg, tol=1e-3):
    """Normalized range per channel: raw pixels in [0, 1] -> [(0-m)/s, (1-m)/s]."""
    m, s = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)
    return (0 - m) / s - tol, (1 - m) / s + tol


def normalize(raw, cfg):
    """Raw image (uint8 0..255 or float 0..1), HxW or CxHxW -> normalized float32 CxHxW."""
    x = np.asarray(raw)
    x = x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32)
    c = cfg["input_shape"][0]
    if x.ndim == 2:
        x = x[None]
    m = np.array(cfg["mean"], np.float32).reshape(c, 1, 1)
    s = np.array(cfg["std"], np.float32).reshape(c, 1, 1)
    return (x - m) / s


def validate(data, cfg):
    """Check a normalized input against the schema. Returns float32 CxHxW or raises InputError."""
    try:
        x = np.asarray(data, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("image must be a nested list of numbers")
    shape = tuple(cfg["input_shape"])
    if x.ndim == 2 and shape[0] == 1:
        x = x[None]                                   # accept HxW for grayscale
    if x.shape != shape:
        raise InputError(f"image must have shape {list(shape)} (or {list(shape[1:])} for grayscale), "
                         f"got {list(x.shape)}")
    if not np.isfinite(x).all():
        raise InputError("image contains NaN or infinite values")
    lo, hi = valid_range(cfg)
    for ch in range(shape[0]):
        mn, mx = float(x[ch].min()), float(x[ch].max())
        if mn < lo[ch] or mx > hi[ch]:
            raise InputError(f"channel {ch} values must be normalized with mean {cfg['mean'][ch]} and "
                             f"std {cfg['std'][ch]}, i.e. in [{lo[ch]:.4f}, {hi[ch]:.4f}]; "
                             f"got [{mn:.4f}, {mx:.4f}]")
    return x


def input_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()[:16]


def drift_feature(x):
    """One number per request for drift checks: mean normalized intensity."""
    return float(np.mean(x))
