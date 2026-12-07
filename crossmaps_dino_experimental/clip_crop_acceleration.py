"""Exact CPU fast path for native uint8 RGB inputs to OpenCLIP.

No temporal cache, approximate embeddings or assumptions about object identity.
The per-channel LUT uses the same float32 operations as the unoptimized crop.
"""
import cv2
import numpy as np


def mask_bounds(mask):
    """Bounds with an exclusive upper edge, or None for an empty mask."""
    m = np.ascontiguousarray(mask, dtype=bool).view(np.uint8)
    x,y,w,h = cv2.boundingRect(m)
    return (x,y,x+w,y+h) if w and h else None


def render_crop(rgb, mask, variant, bg_alpha):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or mask.shape != rgb.shape[:2]:
        raise ValueError("Expected uint8 RGB and an aligned mask")
    if variant in ("full","crop"):
        return rgb.copy()
    if variant not in ("masked","mask","context"):
        raise ValueError("Unknown crop variant")
    # cv2.mean uses a reciprocal internally. Recover exact sums (8-bit input,
    # sums << 2^53) before division to match np.mean's rounding, including
    # exact integers at a uint8 truncation boundary.
    m = np.ascontiguousarray(mask, dtype=bool).view(np.uint8)
    n = cv2.countNonZero(m)
    if n:
        sums = np.rint(np.asarray(cv2.mean(rgb, mask=m)[:3])*n)
        bg = sums/n
    else:
        bg = np.mean(rgb.reshape(-1,3), axis=0)
    if variant in ("mask","masked"):
        out = np.empty_like(rgb)
        out[:] = bg.astype(np.uint8)
    else:
        levels = np.arange(256, dtype=np.float32)[:, None]
        lut = np.clip(bg_alpha*levels + (1.-bg_alpha)*bg.astype(np.float32),0,255).astype(np.uint8)
        out = cv2.LUT(rgb, lut.reshape(256,1,3))
    cv2.copyTo(rgb, m, out)
    return out
