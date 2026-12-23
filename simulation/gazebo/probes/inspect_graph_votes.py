"""Read-only explanation of E30's landmark score, in the two camera frames.

The sealed scorer returns only a scalar. Mirror its assignment here, checking
that the displayed votes reconstruct that scalar without changing the replay.
"""
from itertools import combinations
import math

import numpy as np

import collab_landmarks30 as model
from collab_scene_context import _sample


def _surfaces(view, landmarks):
    """Keep local handles and full depth-interior support in landmark order."""
    rows = []
    for patch in view['surfaces']:
        points = patch['points_camera']
        valid, near, far, _ = _sample(view, points)
        z = points[:, 2]
        points = points[valid & (np.maximum(abs(near-z), abs(far-z)) < .05)]
        if len(points) >= 8:
            rows.append((patch, points))
    if len(rows) != len(landmarks.points):
        raise ValueError('Landmark count differs from E30')
    return rows


def _side(view, rows, landmarks, index):
    patch, points = rows[index]
    sample = points[np.arange(16) * len(points) // 16]
    if not np.array_equal(sample, landmarks.points[index]):
        raise ValueError('Landmark support differs from E30')
    projected = points @ np.asarray(view['K']).T
    h, w = view['depth'].shape
    uv = projected[:, :2] / projected[:, 2:] / [w, h]
    # Preserve the entity: / part: namespace, not the scorer's dense owner index.
    return dict(part=str(patch['local_id']), owner=patch['entity_id'],
                center=landmarks.centers[index].tolist(), points=points.tolist(), uv=uv.tolist())


def _votes(a, b, T):
    """Same candidate gates, stable greedy order and unique owners as consistency."""
    R, t = T[:3, :3].T, T[:3, 3]
    gap = model._squared((a.centers @ R + t)[:, None] - b.centers)
    radius = np.minimum(.55, a.radius[:, None] + b.radius)
    i, j = np.nonzero(gap < (.10 + .6*radius)**2)
    if not len(i):
        return
    x, y = a.points[i] @ R + t, b.points[j]
    d2 = (model._squared(x)[:, :, None] + model._squared(y)[:, None, :]
          - 2*(x @ y.transpose(0, 2, 1)))
    scale = .055 + .15*radius[i, j]
    sx = np.maximum(0., 1-d2.min(2)/(2*scale[:, None]**2)).mean(1)
    sy = np.maximum(0., 1-d2.min(1)/(2*scale[:, None]**2)).mean(1)
    coverage = np.sqrt(sx*sy)
    appearance = 1/(1+model._squared((a.color[i]-b.color[j]) / [.30, .30, .70]))
    affinity = coverage * appearance * np.sqrt(a.weight[i] * b.weight[j])
    used_a, used_b = set(), set()
    for p in np.argsort(-affinity, kind='stable'):
        if affinity[p] < .09:
            break
        u, v = a.owners[i[p]], b.owners[j[p]]
        if u in used_a or v in used_b:
            continue
        used_a.add(u)
        used_b.add(v)
        yield i[p], j[p], dict(affinity=float(affinity[p]), coverage=float(coverage[p]),
                               appearance=float(appearance[p]))


def extract(view_a, view_b, T):
    """Explain T (peer camera from query camera) for two Proposals.view packets."""
    a, b = model.landmarks(view_a), model.landmarks(view_b)
    T = np.asarray(T)
    score = model.consistency(a, b, T)
    pairs, edges = [], []
    if a is not None and b is not None:
        votes = list(_votes(a, b, T))
        if votes:
            left, right = _surfaces(view_a, a), _surfaces(view_b, b)
            for i, j, terms in votes:
                pairs.append(dict(terms, sides=[_side(view_a, left, a, i),
                                                _side(view_b, right, b, j)]))
        for u, v in combinations(range(len(votes)), 2):
            i, j, first = votes[u]
            k, l, second = votes[v]
            da, db = float(a.distances[i, k]), float(b.distances[j, l])
            spread = min(1., max(0., (min(da, db)-.15)/.55))
            if not spread:
                continue
            agreement = spread / (1 + ((da-db)/.12)**2)
            # One unordered edge accounts for both halves of s.T @ A @ s.
            weight = 2*first['affinity']*second['affinity']*agreement
            edges.append(dict(a=u, b=v, da=da, db=db, agreement=agreement, weight=weight))
    edges.sort(key=lambda e: -e['weight'])
    evidence = .45*max((p['affinity'] for p in pairs), default=0.)
    evidence += math.sqrt(math.fsum(e['weight'] for e in edges))
    if not math.isclose(1-math.exp(-evidence/2.5), score, rel_tol=0, abs_tol=1e-12):
        raise ValueError('Displayed votes do not reproduce the E30 landmark score')
    return dict(score=score, pairs=pairs, edges=edges)
