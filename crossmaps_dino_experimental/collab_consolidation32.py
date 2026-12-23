"""E32: a reversible local hierarchy for one causal RGB-D capture.

Only the source computes the tree. Peers receive ordinary context packets,
with parent handles in place of child handles. The original observation,
owner, excluded masks and evidence for each join remain local. No new IDs
are asserted across time, agents, or camera frames.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class _Patch:
    key: str
    owner: str | None
    aux: bool
    xyz: np.ndarray
    uv: np.ndarray
    descriptor: np.ndarray
    color: np.ndarray
    normal: np.ndarray | None
    pitch: float
    lo: np.ndarray
    hi: np.ndarray


def _patch(frame, row):
    owner = row.get('entity_id')
    if (str(owner).startswith(('wall:', 'floor:')) or row.get('recognition_only')
            or not .5 <= row.get('quality', 0.) <= 1):
        return None
    vec = np.asarray(row.get('dino'), dtype=float)
    xyz = np.asarray(row.get('points_camera'), dtype=np.float32)
    if (vec.ndim != 1 or not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-6
            or xyz.ndim != 2 or xyz.shape[1] != 3):
        return None
    xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:, 2] > .12) & (xyz[:, 2] <= 12)]
    if len(xyz) < 8:
        return None
    k = np.asarray(frame['K'])
    uv = np.rint(xyz[:, :2]/xyz[:, 2:] * k.diagonal()[:2] + k[:2, 2]).astype(int)
    h, w = frame['depth'].shape
    keep = ((uv >= 0) & (uv < [w, h])).all(1)
    uv, xyz = uv[keep], xyz[keep]
    x, y = uv.T
    valid = np.abs(frame['depth'][y, x] - xyz[:, 2]) < .04
    if valid.sum() < 8:
        return None
    uv, xyz = uv[valid], xyz[valid]
    color = np.median(frame['rgb'][uv[:, 1], uv[:, 0]], axis=0)
    # A thin line alone cannot define a reliable plane.
    normal = None
    if len(xyz) >= 16:
        centered = xyz - xyz.mean(0)
        _, s, axes = np.linalg.svd(centered, full_matrices=False)
        if (s[1] >= .035*np.sqrt(len(xyz)) and s[2] <= .20*s[1]
                and np.percentile(abs(centered @ axes[2]), 90) <= .028):
            normal = axes[2] if xyz.mean(0) @ axes[2] <= 0 else -axes[2]
    # Account for sampling stride, NOT arbitrarily large physical gaps.
    dist = cv2.batchDistance(xyz, xyz, cv2.CV_32F, K=2)[0]
    pitch = float(np.clip(np.median(dist[:, 1]), .01, .07))
    return _Patch(str(row['local_id']), owner, str(owner).startswith('mask:'),
                  xyz, uv, vec/np.linalg.norm(vec), color, normal, pitch,
                  xyz.min(0), xyz.max(0))


def _similarity(a, b):
    if a.descriptor.shape != b.descriptor.shape:
        return -1., np.inf, np.inf
    logdiff = np.log(np.maximum(a.color, 12) / np.maximum(b.color, 12))
    return (float(a.descriptor @ b.descriptor), float(np.ptp(logdiff)),
            float(np.max(abs(a.color-b.color))))


def _plane(a, b):
    if a.normal is None or b.normal is None:
        return None
    dot = np.clip(a.normal @ b.normal, -1, 1)
    angle = float(np.degrees(np.arccos(dot)))
    delta = a.xyz.mean(0) - b.xyz.mean(0)
    offset = float(max(abs(delta @ a.normal), abs(delta @ b.normal)))
    return angle, offset


def _seam(frame, a, b, dist, idx):
    # A close pair of sparse boundary points can straddle empty space.
    # Require multiple distinct, spatially spread contacts with a continuous
    # depth ribbon between them. An occluder or missing depth is not support.
    i, = np.where(dist <= min(.09, 1.65*max(a.pitch, b.pitch)))
    j = idx[i]
    if len(np.unique(j)) < 3:
        return False
    start, end = a.uv[i], b.uv[j]
    alpha = np.linspace(0., 1., 9)[None, :]
    u, v = np.rint(start.T[:, :, None]*(1-alpha) + end.T[:, :, None]*alpha).astype(int)
    predicted = 1/((1-alpha)/a.xyz[i, 2:3] + alpha/b.xyz[j, 2:3])
    ok = (abs(frame['depth'][v, u] - predicted) <= .028).all(1)
    if np.unique(j[ok]).size < 3:
        return False
    mid = .5*(a.xyz[i[ok]] + b.xyz[j[ok]])
    return np.linalg.norm(np.ptp(mid, axis=0)) >= .07


def _candidate(frame, a, b):
    similarity, chroma, delta = _similarity(a, b)
    if similarity < .65 or chroma > .48 or delta > 60:
        return None
    d, idx = cv2.batchDistance(a.xyz, b.xyz, cv2.CV_32F, K=1)
    gap = float(d.min())
    if gap > .09:
        return None
    edge = dict(a=a.key, b=b.key, gap_m=gap, dino=similarity)
    # Symmetric containment for duplicate native surfaces. An auxiliary
    # oversegmentation mask may instead be nested inside a larger surface.
    tol = min(.052, .90*max(a.pitch, b.pitch))
    reverse = None
    if gap < tol:
        reverse = cv2.batchDistance(b.xyz, a.xyz, cv2.CV_32F, K=1)
        x, y = float(np.mean(d < tol)), float(np.mean(reverse[0] < tol))
        if a.aux or b.aux:
            coverage = x if a.aux else y
            if (coverage >= .65 or min(x,y) >= .42 and max(x,y) >= .72):
                return dict(edge, kind='duplicate', overlap=coverage)
        elif min(x,y) >= .65 and max(x,y) >= .8 and similarity >= .80:
            return dict(edge, kind='duplicate', overlap=min(x,y))
    if a.aux or b.aux or min(len(a.xyz),len(b.xyz)) < 12:
        return None
    if not _seam(frame, a, b, d[:, 0], idx[:, 0]):
        # A cropped part may have no forward nearest neighbours along
        # a seam sampled in the reverse direction.
        if reverse is None:
            reverse = cv2.batchDistance(b.xyz, a.xyz, cv2.CV_32F, K=1)
        if not _seam(frame, b, a, reverse[0][:, 0], reverse[1][:, 0]):
            return None
    plane = _plane(a, b)
    if plane is not None and plane[0] <= 7:
        if plane[1] <= .035 and similarity >= .78 and chroma <= .27 and delta <= 27:
            return dict(edge, kind='plane', angle_deg=plane[0], offset_m=plane[1])
        return None
    # Colour is more distinctive on saturated upholstery than on a row
    # of neutral fronts. Do not use this route to rejoin parallel planes.
    saturated = min(np.ptp(a.color), np.ptp(b.color)) >= 40
    if (similarity >= (.72 if saturated else .88) and chroma <= .32 and delta <= 32
            and min(np.max(a.color), np.max(b.color)) >= 45
            and (plane is None or 20 <= plane[0] <= 145)):
        return dict(edge, kind='object')
    return None


def _compatible(parts, kind):
    # Check every merge against the accumulated cluster, not just its
    # last edge. In particular a broad wall cannot bridge two objects.
    if kind == 'object':
        # Trim sparse background returns at silhouettes for the size
        # test only. The seam still has to pass on measured depth.
        xyz = np.concatenate([p.xyz for p in parts])
        size = np.ptp(np.percentile(xyz, [5,95], axis=0), axis=0)
        if np.linalg.norm(size) > 1.65 or len(parts) > 8:
            return False
    for i, a in enumerate(parts):
        for b in parts[:i]:
            sim, chroma, delta = _similarity(a,b)
            if sim < .67 or chroma > .47 or delta > 45:
                return False
            if kind == 'plane':
                plane = _plane(a,b)
                if plane is None or plane[0] > 8 or plane[1] > .045:
                    return False
    return True


def _edges(frame, parts):
    proposals = []
    lo = np.array([a.lo for a in parts])
    hi = np.array([a.hi for a in parts])
    for i,a in enumerate(parts):
        nearby = ((hi[:i] >= a.lo-.09) & (lo[:i] <= a.hi+.09)).all(1)
        for j in np.flatnonzero(nearby):
            b = parts[j]
            if (a.aux and b.aux) or (a.owner is not None and a.owner == b.owner):
                continue
            edge = _candidate(frame,a,b)
            if edge:
                proposals.append(edge)
    return sorted(proposals, key=lambda e:(-e.get('overlap',0),-e['dino'],e['a'],e['b']))


def analyze(frame):
    """Build nested owner partitions. No pose, peer or later frame is used."""
    original = {str(s['local_id']):s.get('entity_id') for s in frame['surfaces']}
    if len(original) != len(frame['surfaces']):
        raise ValueError('Part IDs must be unique within a capture')
    valid = [p for row in frame['surfaces'] if (p := _patch(frame,row)) is not None]
    by_id = {p.key:p for p in valid}
    aux = {k for k,v in original.items() if str(v).startswith('mask:')}
    owners = dict(J=original)
    # Canonical direction for the nearest-neighbour seam probe:
    # sample from the more densely observed side first (ties by ID).
    edges = _edges(frame, sorted(valid, key=lambda p:(len(p.xyz), p.key)))
    # A missing track is a singleton, never a shared "unknown" owner.
    groups = {}
    for k,v in original.items():
        groups.setdefault(('raw',k) if v is None else ('id',v),set()).add(k)
    group = {k:g for g in groups.values() for k in g}
    links, aliases = [], {}
    for stage,kind in [('D','duplicate'),('F','plane'),('O','object')]:
        for edge in edges:
            if edge['kind'] != kind:
                continue
            a,b = edge['a'], edge['b']
            if a in aux or b in aux:
                if b in aux:
                    a,b = b,a
                # A nested mask may describe a native part, but never
                # bridge native owners or qualify as a second landmark.
                if a not in aliases and original[b] is not None:
                    aliases[a] = b
                    links.append(edge)
                continue
            if group[a] is group[b]:
                continue
            merged = group[a] | group[b]
            keys = sorted(merged)
            if not all(k in by_id for k in keys):
                continue
            if not _compatible([by_id[k] for k in keys],kind):
                continue
            for k in keys:
                group[k] = merged
            links.append(edge)
        result = original.copy()
        for g in {id(g):g for g in group.values()}.values():
            if len(g) < 2 or (original[min(g)] is not None and
                              len({original[k] for k in g}) == 1):
                continue
            # Reuse the largest tracked contributor, breaking ties by ID.
            tracked = [k for k in g if original[k] is not None]
            label = (original[max(tracked,key=lambda k:(len(by_id[k].xyz),k))]
                     if tracked else 'group:'+min(g))
            for k in g:
                result[k] = label
        for k,ref in aliases.items():
            result[k] = result[ref]
        owners[stage] = result
    return dict(owners=owners,links=links,aux=sorted(aux))


def apply(frame, tree, stage):
    """Alias native owners only. Preserve all points, row order and exclusions."""
    before = {str(s['local_id']):s.get('entity_id') for s in frame['surfaces']}
    if tree['owners']['J'] != before:
        raise ValueError('Wrong local hierarchy for this capture')
    aux = set(tree['aux'])
    assigned = tree['owners'][stage]
    # Auxiliary masks are never promoted to ordinary graph evidence.
    return dict(frame, surfaces=[
        dict(s,entity_id=before[k] if k in aux else assigned[k])
        for s in frame['surfaces'] for k in [str(s['local_id'])]])
