"""One optional, hypothesis-free visual proposal for oblique indoor views.

Each camera independently finds a near-vertical surface in its own measured
depth, and rotates a virtual pinhole image to face it. This supplies additional
appearance matches, NOT a relative pose estimate. Convert pixels back to their
original calibrated cameras before any fit, train/holdout split or audit.
"""
from collections import OrderedDict
import math
from threading import Lock
import weakref

import cv2
import numpy as np

from collab_pnp import _unique_matches
from collab_visual_matches import visual_matches


_CACHE = OrderedDict()
_LOCK = Lock()
_LIMIT = 4
_MAX_PIXELS = 1920*1080
_MAX_PROPOSALS = 512
_NAME = 'vertical_surface_rectified_and_native_mutual'


def _rectify(frame):
    rgb, depth, K = (frame[k] for k in ('rgb', 'depth', 'K'))
    h, w = depth.shape
    if h*w > _MAX_PIXELS or min(h, w) < 32:
        return None
    key = id(rgb), id(depth), K.tobytes()
    with _LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0]() is rgb and cached[1]() is depth:
            _CACHE.move_to_end(key)
            return cached[2]
    stride = max(8, math.ceil(math.sqrt(depth.size / 12000)))
    z = depth[::stride, ::stride]
    y, x = np.mgrid[0:h:stride, 0:w:stride]
    valid = np.isfinite(z) & (z > .15) & (z < 8.)
    z = np.where(valid, z, 0.)
    p = np.stack(((x-K[0,2])*z/K[0,0], (y-K[1,2])*z/K[1,1], z), axis=2)
    dx, dy = p[1:-1,2:] - p[1:-1,:-2], p[2:,1:-1] - p[:-2,1:-1]
    normal = np.cross(dx, dy)
    length = np.linalg.norm(normal, axis=2)
    normal /= np.maximum(1.e-6, length[:, :, None])
    normal[normal[:,:,2] < 0] *= -1
    good = (valid[1:-1,1:-1] & valid[1:-1,2:] & valid[1:-1,:-2] & valid[2:,1:-1] & valid[:-2,1:-1]
            & (length > 1.e-6) & (np.abs(normal[:,:,1]) < .22) & (normal[:,:,2] > .45)
            & (np.maximum(np.linalg.norm(dx, axis=2), np.linalg.norm(dy, axis=2)) < .6))
    angles = np.degrees(np.arctan2(normal[:,:,0][good], normal[:,:,2][good]))
    edges = np.arange(-65., 66., 4.)
    hist, _ = np.histogram(angles, bins=edges)
    peak = int(np.argmax(hist))
    if hist[peak] < max(24, .1*len(angles)):
        return None
    yaw = float(np.median(angles[(angles >= edges[peak]) & (angles <= edges[peak+1])]))
    rotation = cv2.Rodrigues(np.array([0., -math.radians(yaw), 0.]))[0]
    H = K @ rotation @ np.linalg.inv(K)
    center = H @ [w/2, h/2, 1.]
    pan = np.eye(3)
    pan[:2,2] = [w/2, h/2] - center[:2] / center[2]
    H = pan @ H
    result = dict(rgb=cv2.warpPerspective(rgb, H, (w,h))), np.linalg.inv(H), yaw
    with _LOCK:
        _CACHE[key] = weakref.ref(rgb), weakref.ref(depth), result
        _CACHE.move_to_end(key)
        while len(_CACHE) > _LIMIT:
            _CACHE.popitem(last=False)
    return result


def _original(pixels, inv):
    hp = np.column_stack((pixels, np.ones(len(pixels)))) @ inv.T
    return np.divide(hp[:,:2], hp[:,2:], out=np.full((len(pixels),2),np.nan), where=hp[:,2:] > 1.e-6)


def perspective_matches(source, target, native):
    """Bounded extra family; no scene labels, camera poses, or candidate transform."""
    empty = np.empty((0,2), np.float32)
    unavailable = dict(matcher=_NAME, source_features=0, target_features=0, visual_matches=0)
    a, b = _rectify(source), _rectify(target)
    if a is None or b is None or max(abs(a[2]),abs(b[2])) < 5.:
        return empty, empty, unavailable
    x, y, extra = visual_matches(a[0], b[0])
    x, y = _original(x, a[1]), _original(y, b[1])
    valid = np.ones(len(x), bool)
    for p, f in ((x,source),(y,target)):
        h, w = f['depth'].shape
        valid &= (p[:,0] > 5) & (p[:,0] < w-6) & (p[:,1] > 5) & (p[:,1] < h-6)
    # Both lists are ranked by mutual descriptor distinctiveness. Use at most
    # 256 of each before pooling; cap pairwise neighborhood work even in clutter.
    p = np.vstack((x[valid][:_MAX_PROPOSALS//2], native[0][:_MAX_PROPOSALS//2]))
    q = np.vstack((y[valid][:_MAX_PROPOSALS//2], native[1][:_MAX_PROPOSALS//2]))
    ids = _unique_matches(p, q)
    p, q = p[ids], q[ids]
    # Require nearby independent image points with compatible displacement,
    # not a model fitted on the eventual held-out depths. Discontinuous flow
    # from occlusion/parallax may discard matches; it never licenses a merge.
    dp, dq = p[:,None,:]-p[None,:,:], q[:,None,:]-q[None,:,:]
    lp, lq = np.linalg.norm(dp, axis=2), np.linalg.norm(dq, axis=2)
    near = np.minimum(lp,lq)
    coherent = ((near>=12.) & (np.maximum(lp,lq)<=.20*np.hypot(*source['depth'].shape))
                & (np.linalg.norm(dp-dq,axis=2) < 7.+.40*near))
    keep = coherent.sum(axis=1)>=2
    return p[keep], q[keep], dict(extra, matcher=_NAME, rectification_yaw_deg=[a[2],b[2]],
                                  visual_matches=int(keep.sum()))
