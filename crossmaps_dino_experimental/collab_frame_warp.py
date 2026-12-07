"""Experimental one-frame RGB-D reprojection, independent of ROS and model weights."""

import numpy as np


def _camera(K, T):
    K, T = np.asarray(K, dtype=np.float64), np.asarray(T, dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not np.isclose(K[1, 0], 0)
            or not np.allclose(K[2], (0, 0, 1))):
        raise ValueError("Expected rectified pinhole intrinsics for the supplied depth raster")
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], (0, 0, 0, 1))
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-4)):
        raise ValueError("Expected a finite rigid common-frame-from-optical transform")
    return K, T


def _static_mask(mask, shape):
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError("Static masks must be boolean and match their own depth raster")
    return mask


def warp_labels(prev_labels, prev_depth, prev_K, prev_T, depth, K, T, *,
                stride=1, depth_atol_m=0.03, depth_rtol=0.01,
                prev_static=None, static=None):
    """Project previous integer labels into the current RGB-aligned depth raster.

    Both depth images measure optical **z in metres**. K is the 3x3 rectified
    camera matrix at that image's resolution; T is common-frame <- optical at
    capture time. Rasters may differ in size. Returns int32; zero means unknown.

    Only the nearest projected source surface can support a label, and the
    target must measure that depth within depth_atol_m + depth_rtol * target_z.
    Unlabelled or non-static source samples still occlude. Contradictory labels
    tied at the front surface abstain. Optional boolean masks exclude known
    moving pixels; matching depth alone cannot detect all moving objects.

    Samples every stride-th source pixel per axis without interpolating IDs,
    filling holes or persisting identities. Time is linear in the input and
    output pixels; scratch space scales with sampled pixels + target pixels,
    not the number or magnitude of distinct IDs.
    """
    src, dst, ids = map(np.asarray, (prev_depth, depth, prev_labels))
    for z in (src, dst):
        if z.ndim != 2 or not all(z.shape) or z.dtype.kind not in "iuf":
            raise ValueError("Expected a non-empty metric depth raster")
    if ids.shape != src.shape or ids.dtype.kind not in "iu":
        raise ValueError("Expected an integer label for every source depth pixel")
    if ids.max() > np.iinfo(np.int32).max:
        raise ValueError("Positive labels must fit int32")
    if (isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer))
            or stride < 1):
        raise ValueError("stride must be a positive integer")
    if not all(np.isfinite(t) and t >= 0 for t in (depth_atol_m, depth_rtol)):
        raise ValueError("Depth tolerances must be finite and nonnegative")
    prev_K, prev_T = _camera(prev_K, prev_T)
    K, T = _camera(K, T)
    prev_static = _static_mask(prev_static, src.shape)
    static = _static_mask(static, dst.shape)

    out = np.zeros(dst.shape, dtype=np.int32)
    sampled = src[::stride, ::stride]
    ys, xs = np.nonzero(np.isfinite(sampled) & (sampled > 0))
    if not xs.size:
        return out
    z = sampled[ys, xs].astype(np.float64)
    xs, ys = xs * stride, ys * stride
    label = np.maximum(ids[ys, xs], 0).astype(np.int32)
    if prev_static is not None:
        label[~prev_static[ys, xs]] = 0
    if not np.any(label):
        return out

    # Apply inv(T) @ prev_T without inverting a general 4x4 matrix. Poses
    # may have large absolute translations in the common reference frame.
    R = T[:3, :3].T @ prev_T[:3, :3]
    t = T[:3, :3].T @ (prev_T[:3, 3] - T[:3, 3])
    yn = (ys - prev_K[1, 2]) / prev_K[1, 1]
    xn = (xs - prev_K[0, 2] - prev_K[0, 1] * yn) / prev_K[0, 0]
    x, y = xn * z, yn * z
    tx = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
    ty = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]
    tz = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
    h, w = dst.shape
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = (K[0, 0] * tx + K[0, 1] * ty) / tz + K[0, 2]
        v = K[1, 1] * ty / tz + K[1, 2]
    inside = ((tz > 0) & np.isfinite(tz) & (u >= -0.5) & (u < w - 0.5)
              & (v >= -0.5) & (v < h - 0.5))
    if not np.any(inside):
        return out
    pixel = (np.floor(v[inside] + 0.5).astype(np.intp) * w
             + np.floor(u[inside] + 0.5).astype(np.intp))
    z_proj, label = tz[inside], label[inside]

    # Resolve visibility BEFORE depth agreement: do not fish out a matching
    # background ID when the front surface is missing, unowned, or disagrees.
    front = np.full(dst.size, np.inf)
    np.minimum.at(front, pixel, z_proj)
    measured = dst.ravel()[pixel]
    keep = (z_proj <= front[pixel] + 1e-6) & np.isfinite(measured) & (measured > 0)
    with np.errstate(invalid="ignore"):
        keep &= np.abs(z_proj - measured) <= depth_atol_m + depth_rtol * measured
    if static is not None:
        keep &= static.ravel()[pixel]
    pixel, label = pixel[keep], label[keep]
    flat = out.ravel()
    flat[pixel] = label
    # The arbitrary tie winner is used only to detect disagreement. The final
    # output is independent of sample order, including ties with unknown.
    disagree = label != flat[pixel]
    flat[pixel[disagree]] = 0
    return out
