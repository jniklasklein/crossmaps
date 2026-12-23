"""Post-fit, pair-local scene consistency check for research replays.

Inputs are *observed* surfaces and RGB-D under an already estimated pose.
No cross-view identity, odometry, global map or room labels. A conflict is
negative evidence only; underconstrained scenes do not get a positive vote.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass
class _Node:
    owner: str
    points: np.ndarray
    center: np.ndarray


def _nodes(view):
    for i, patch in enumerate(view.get('surfaces', ())):
        owner = patch.get('entity_id')
        if (patch.get('recognition_only') or not .5 <= patch.get('quality', 0) <= 1
                or str(owner).startswith(('mask:', 'floor:', 'wall:'))):
            continue
        p = np.asarray(patch.get('points_camera'), dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3:
            continue
        p = p[np.isfinite(p).all(axis=1) & (p[:,2] > .12) & (p[:,2] <= 12.)]
        if len(p) < 12:
            continue
        # A sprawling wall/floor is not a compact landmark. Trim stray boundary points.
        lo, center, hi = np.percentile(p, [10, 50, 90], axis=0)
        if not .07 <= np.linalg.norm(hi-lo) <= 1.25:
            continue
        yield _Node('part:'+str(i) if owner is None else 'entity:'+str(owner),p,center)


def _sample(view, points):
    """Erode foreground silhouettes by testing depth a few pixels either side."""
    depth, k = view['depth'], view['K']
    h, w = depth.shape
    z = points[:,2]
    u,v = np.rint(points[:,:2] * [k[0,0], k[1,1]] / np.maximum(z[:,None],.12) +
                  [k[0,2], k[1,2]]).astype(int).T
    inside = (u>=2) & (v>=2) & (u<w-2) & (v<h-2) & (z>.12) & (z<=12.)
    u,v = u.clip(2,w-3), v.clip(2,h-3)
    samples = depth[v[:,None]+[0,-2,2,0,0],u[:,None]+[0,0,0,-2,2]]
    low, high = samples.min(axis=1), samples.max(axis=1)
    measured = inside & (low>.12) & (high<=12.) & np.isfinite(high)
    return measured, low, high, view['rgb'][v,u]


def _color(rgb):
    # Relative chromaticity and log intensity. Remove the common shift between
    # cameras on shared measured surfaces before comparing localized changes.
    b,g,r = np.log(np.maximum(rgb.astype(np.float32), 8.)).T
    return np.column_stack((r-g, b-g, (r+g+b)/3))


def _conflicts(nodes, a, b, pose):
    if not nodes:
        return [], 0
    sizes = np.array([len(n.points) for n in nodes])
    p = np.concatenate([n.points for n in nodes])
    q = p @ pose[:3,:3].T + pose[:3,3]
    va, na, fa, ra = _sample(a,p)
    vb, nb, fb, rb = _sample(b,q)
    z = q[:,2]
    valid = va & vb & (np.maximum(abs(na-p[:,2]),abs(fa-p[:,2])) < .05)
    tol = .06 + .012*z
    empty = valid & (nb > z+tol)
    visible = valid & (np.maximum(abs(nb-z),abs(fb-z)) < tol)
    color_ok = visible & (ra.max(axis=1)>32) & (rb.max(axis=1)>32)
    delta = _color(ra)-_color(rb)
    changed = np.zeros_like(visible)
    if color_ok.sum() >= 48:
        diff = delta - np.median(delta[color_ok], axis=0)
        changed = color_ok & ((np.linalg.norm(diff[:,:2],axis=1) > .35) |
                              (np.abs(diff[:,2]) > .55))
    # Missing measurements, occlusion and unstable silhouettes are unknown.
    starts = np.cumsum(sizes)-sizes
    def counts(mask):
        return np.add.reduceat(mask.astype(int),starts)
    observed = counts(visible|empty)
    free, color = counts(empty), counts(changed)
    tested = observed >= np.maximum(10, .30*sizes)
    bad = tested & ((free+color) >= .55*observed)
    conflicts = [(nodes[i], 'empty' if free[i]>=color[i] else 'appearance')
                 for i in np.flatnonzero(bad)]
    return conflicts, int(tested.sum())


def _distributed(points, owners):
    """Conflict graph: require a triangle, not three parts of one object."""
    if len(points) < 3:
        return False
    points = np.asarray(points)
    d = np.linalg.norm(points[:,None]-points[None,:],axis=2)
    for i,j,k in combinations(range(len(points)),3):
        lengths = d[i,j],d[j,k],d[i,k]
        if (min(lengths) >= .35 and max(lengths) >= .9
                and len({owners[i],owners[j],owners[k]})==3):
            return True
    return False


def assess(source, target, T_target_source):
    """Only withhold a native pass. Return symmetric, label-free diagnostics."""
    pose = np.asarray(T_target_source, dtype=float)
    inverse = np.linalg.inv(pose)
    left, na = _conflicts(list(_nodes(source)),source,target,pose)
    right, nb = _conflicts(list(_nodes(target)),target,source,inverse)
    points = [n.center for n,_ in left]
    points.extend(inverse[:3,:3] @ n.center + inverse[:3,3] for n,_ in right)
    owners = [(side,n.owner) for side,rows in enumerate((left,right)) for n,_ in rows]
    n = len(points)
    free = sum(reason=='empty' for _,reason in left+right)
    return dict(veto=_distributed(points, owners), node_veto=n>=3, tested=na+nb,
                conflicts=n, free=free, appearance=n-free)
