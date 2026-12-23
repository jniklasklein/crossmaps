"""E31: report visible part correspondences separately from their layout votes.

Only the query is local. The remote Capture is exactly E30's already paid
packet, including its compactness filter. The score is a search prior, never
a shared ID, registration result or authorization to fuse a measurement.
"""
from dataclasses import dataclass

import numpy as np

import collab_cached_layout30 as layout
from collab_landmarks30 import Landmarks, _squared
from collab_scene_context import _sample


@dataclass(frozen=True)
class Local(Landmarks):
    parts: tuple
    scale: np.ndarray


@dataclass(frozen=True)
class Pair:
    i: int
    j: int
    coverage: float
    appearance: float
    affinity: float
    vote: float
    shared: bool
    expanded: bool
    legacy: bool


@dataclass(frozen=True)
class Report:
    pairs: tuple
    agreement: np.ndarray
    score: float


def prepare(frame):
    """E30 local packet eligibility except the binary size gate."""
    surfaces = []
    for i, patch in enumerate(frame.get('surfaces', ())):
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
        lo, hi = np.percentile(p, [10, 90], axis=0)
        span = np.linalg.norm(hi-lo)
        if span <= 0:
            continue
        # Squared ratio of observed length to the nearest compact boundary.
        # This attenuates voting power, not discovery or depth reliability.
        scale = min(1., span/.07, 1.25/span)**2
        surfaces.append(dict(points_camera=p, entity_id='part:'+str(i) if owner is None
                             else 'entity:'+str(owner), local_id=str(patch.get('local_id', i)),
                             quality=1., scale=scale))
    return dict(frame, surfaces=surfaces)


def query(frame):
    view = prepare(frame)
    result = layout.describe(view)
    if result.objects is None:
        return result
    # Retain row provenance after the frozen depth-interior filter. One
    # vectorized pass, in original order; no dependence on local ID strings.
    patches = view['surfaces']
    xyz = np.concatenate([s['points_camera'] for s in patches])
    valid, near, far, _ = _sample(view, xyz)
    valid &= np.maximum(abs(near-xyz[:,2]), abs(far-xyz[:,2])) < .05
    offsets = np.cumsum([0]+[len(s['points_camera']) for s in patches[:-1]])
    counts = np.add.reduceat(valid, offsets)
    kept = tuple(s for s,n in zip(patches, counts) if n >= 8)
    if len(kept) != len(result.objects.radius):
        raise ValueError('Mismatched landmark provenance')
    result.objects = Local(**vars(result.objects), parts=kept,
                           scale=np.array([s['scale'] for s in kept]))
    return result


def _discover(i, j, affinity, a, b):
    # Preserve the compact assignments exactly: a newly visible fragment
    # must not steal an established match. Extras must be mutual best at
    # the part (not entity) level, including competition from occupied rows.
    order = np.argsort(-affinity, kind='stable')
    used_a, used_b, kept = set(), set(), []
    best_a, best_b = {}, {}
    for p in order:
        if affinity[p] < .09:
            break
        best_a.setdefault(i[p], p)
        best_b.setdefault(j[p], p)
        if a.scale[i[p]] < 1:
            continue
        u, v = a.owners[i[p]], b.owners[j[p]]
        if u not in used_a and v not in used_b:
            used_a.add(u)
            used_b.add(v)
            kept.append(p)
    taken_a, taken_b = set(i[kept]), set(j[kept])
    legacy = len(kept)
    for p in best_a.values():
        if best_b[j[p]] == p and i[p] not in taken_a and j[p] not in taken_b:
            kept.append(p)
    return kept, legacy


def _budget(owners, strength):
    # Each owner's total influence is at most its strongest correspondence.
    total = np.bincount(owners, weights=strength)
    cap = np.zeros_like(total)
    np.maximum.at(cap, owners, strength)
    return (cap[owners]/total[owners], np.bincount(owners)[owners]>1)


def correspond(a, b, T):
    """Score predicted camera-space support; keep separate, bounded votes."""
    empty = Report((), np.zeros((0, 0)), 0.)
    if a is None or b is None:
        return empty
    # Same gates, colour, 16-point bidirectional overlap and reliability as E30.
    T = np.asarray(T)
    R, t = T[:3,:3].T, T[:3,3]
    gap = _squared((a.centers @ R + t)[:,None] - b.centers)
    radius = np.minimum(.55, a.radius[:,None] + b.radius)
    i,j = np.nonzero(gap < (.10 + .6*radius)**2)
    if not len(i):
        return empty
    x, y = a.points[i] @ R + t, b.points[j]
    d2 = _squared(x)[:,:,None] + _squared(y)[:,None,:] - 2*(x @ y.transpose(0,2,1))
    scale = .055 + .15*radius[i,j]
    sx = np.maximum(0., 1-d2.min(2)/(2*scale[:,None]**2)).mean(1)
    sy = np.maximum(0., 1-d2.min(1)/(2*scale[:,None]**2)).mean(1)
    coverage = np.sqrt(sx*sy)
    appearance = 1/(1+_squared((a.color[i]-b.color[j]) / [.30,.30,.70]))
    affinity = coverage * appearance * np.sqrt(a.weight[i] * b.weight[j])
    kept, legacy = _discover(i, j, affinity, a, b)
    if not kept:
        return empty
    i,j = i[kept], j[kept]
    u,v = a.owners[i], b.owners[j]
    strength = affinity[kept] * a.scale[i]
    left, shared_a = _budget(u, strength)
    right, shared_b = _budget(v, strength)
    votes = strength * np.minimum(left,right)
    pairs = tuple(Pair(int(i[k]),int(j[k]),float(coverage[p]),float(appearance[p]),
                       float(affinity[p]),float(votes[k]),bool(shared_a[k] or shared_b[k]),
                       bool(a.scale[i[k]]<1),k<legacy) for k,p in enumerate(kept))
    da, db = a.distances[i[:,None],i], b.distances[j[:,None],j]
    agreement = np.clip((np.minimum(da,db)-.15)/.55,0.,1.) / (1 + ((da-db)/.12)**2)
    agreement[(u[:,None]==u) | (v[:,None]==v)] = 0.
    evidence = .45*votes.max() + np.sqrt(votes @ agreement @ votes)
    return Report(pairs, agreement, float(1 - np.exp(-evidence/2.5)))


def rerank(query, choices, placement):
    if placement is None or len(choices)<2:
        return choices[0][0]
    predicted = placement @ query.pose
    def score(row):
        _,cosine,target = row
        T = np.linalg.inv(target.pose) @ predicted
        overlap = .5*(layout._coverage(query,target,T) + layout._coverage(target,query,np.linalg.inv(T)))
        base = cosine + .22*overlap + .05*max(0., T[2,2])
        return base + .22*correspond(query.objects,target.objects,T).score
    return max(choices,key=score)[0]
