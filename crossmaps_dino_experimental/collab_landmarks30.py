"""E30: positive object support for choosing among already paid RGB-D views.

Each measured part keeps its own surface. Local owners only limit voting;
their names have no meaning across cameras. Nothing here confirms a pose.
"""
from dataclasses import dataclass

import numpy as np

from collab_scene_context import _color, _sample


@dataclass(frozen=True)
class Landmarks:
    points: np.ndarray
    centers: np.ndarray
    radius: np.ndarray
    color: np.ndarray
    weight: np.ndarray
    owners: np.ndarray
    distances: np.ndarray


def _squared(delta):
    return np.einsum('...i,...i->...', delta, delta)


def landmarks(view):
    """Pool only samples on the measured surface, away from depth edges."""
    parts = view.get('surfaces', ())
    if not parts:
        return None
    xyz = np.concatenate([s['points_camera'] for s in parts])
    valid, near, far, rgb = _sample(view, xyz)
    z = xyz[:, 2]
    valid &= np.maximum(abs(near-z), abs(far-z)) < .05
    colors = _color(rgb)
    rows = []
    start = 0
    for k, part in enumerate(parts):
        size = len(part['points_camera'])
        end = start + size
        indices = np.flatnonzero(valid[start:end]) + start
        start = end
        if len(indices) < 8:
            continue
        p = xyz[indices]
        center = np.median(p, axis=0)
        radius = np.percentile(np.sqrt(_squared(p-center)), 80)
        # A few representative measurements, not bounding box corners.
        sample = p[np.arange(16) * len(p) // 16]
        color = np.median(colors[indices], axis=0)
        owner = part.get('entity_id')
        # Downweight small, silhouette-dominated or unassociated fragments.
        weight = np.sqrt(min(1., len(p)/40) * len(p)/size)
        if owner is None or str(owner).startswith('part:'):
            weight *= .72
        rows.append((sample, center, radius, color, weight,
                     ('missing', k) if owner is None else ('owner', owner)))
    if not rows:
        return None
    samples, centers, radius, color, weight, labels = zip(*rows)
    centers = np.stack(centers)
    owners = {key:i for i,key in enumerate(dict.fromkeys(labels))}
    return Landmarks(np.stack(samples), centers, np.array(radius), np.stack(color),
                     np.array(weight), np.array([owners[x] for x in labels]),
                     np.sqrt(_squared(centers[:,None]-centers[None])))


def consistency(query_landmarks, target_landmarks, T_targetcam_from_querycam):
    """Soft support in [0,1] under a proposed camera transform.

    Bidirectional nearest-surface support tolerates cropped parts. Greedy
    assignment enforces one-to-one ownership, followed by a neighborhood
    check: rigid motion must preserve separations in both views. Unseen
    parts are unknown, not contradictions.
    """
    a, b = query_landmarks, target_landmarks
    if a is None or b is None:
        return 0.
    T = np.asarray(T_targetcam_from_querycam)
    R, t = T[:3,:3].T, T[:3,3]
    centers = a.centers @ R + t
    gap = _squared(centers[:,None] - b.centers)
    radius = np.minimum(.55, a.radius[:,None] + b.radius)
    i,j = np.nonzero(gap < (.10 + .6*radius)**2)
    if not len(i):
        return 0.

    # Bounded by 16 x 16 distances for each nearby patch pair. Tolerate
    # greater sample spacing on larger surfaces without relaxing arbitrarily.
    x, y = a.points[i] @ R + t, b.points[j]
    d2 = _squared(x)[:,:,None] + _squared(y)[:,None,:] - 2*(x @ y.transpose(0,2,1))
    scale = .055 + .15*radius[i,j]
    support_x = np.maximum(0., 1-d2.min(2)/(2*scale[:,None]**2)).mean(1)
    support_y = np.maximum(0., 1-d2.min(1)/(2*scale[:,None]**2)).mean(1)
    coverage = np.sqrt(support_x*support_y)
    chroma = _squared((a.color[i]-b.color[j]) / [.30,.30,.70])
    appearance = 1/(1+chroma)
    affinity = coverage * appearance * np.sqrt(a.weight[i] * b.weight[j])

    used_a, used_b, keep = set(), set(), []
    for p in np.argsort(-affinity, kind='stable'):
        if affinity[p] < .09:
            break
        u, v = a.owners[i[p]], b.owners[j[p]]
        if u in used_a or v in used_b:
            continue
        used_a.add(u)
        used_b.add(v)
        keep.append(p)
    if not keep:
        return 0.

    i, j, score = i[keep], j[keep], affinity[keep]
    da = a.distances[i[:,None], i]
    db = b.distances[j[:,None], j]
    spread = np.clip((np.minimum(da,db)-.15)/.55, 0., 1.)
    agreement = spread / (1 + ((da-db)/.12)**2)
    # One isolated part gives weak support; several distant rigid neighbors
    # contribute more than splitting a single object into repeated pieces.
    evidence = .45*score.max() + np.sqrt(score @ agreement @ score)
    return float(1 - np.exp(-evidence/2.5))
