"""Positive scene evidence from measured DINO parts outside the layout landmarks.

The two submaps choose reciprocal correspondences *before* consulting the pose.
No reference poses, overlap labels, candidate ranks or outcomes enter this probe.
This tests local evidence in replay, not the cost of sending it over the wire.
"""
import json

import numpy as np

from full_semantic import load_frames
from paired_metrics import gravity
from paired_objects import read_run
from paired_prepare import ORDER


def _observations(centres, frames):
    """Keep 3D medians and unit appearance vectors, in the drive's local frame."""
    for c, f in zip(centres, frames, strict=True):
        if c['key'] != f['id']:
            raise ValueError('Mismatched centre frame')
        T = f['T_local_camera']
        for s in f['surfaces']:
            if s.get('recognition_only') or not .3 <= s['quality'] <= 1:
                continue
            p, v = s['points_camera'], s['dino']
            if p is None or v is None or not np.isfinite(v).all():
                continue
            p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0)]
            norm = np.linalg.norm(v)
            if len(p) < 3 or not (0 < norm < np.inf):
                continue
            owner = ('entity', s['entity_id']) if s['entity_id'] else ('part', s['local_id'])
            xyz = np.median(p @ T[:3, :3].T + T[:3, 3], axis=0)
            yield c['t'], owner, xyz, v / norm


def _submaps(centres, frames):
    """Use the E17 time window and closest 40 distinct owners within 15 m."""
    obs = list(_observations(centres, frames))
    stamps = np.array([o[0] for o in obs])
    xyz = np.asarray([o[2] for o in obs]).reshape(-1, 3)
    for i, c in enumerate(centres):
        lo = centres[i-1]['t'] - 50*10**9 if i else -np.inf
        hi = centres[i+1]['t'] + 50*10**9 if i+1 < len(centres) else np.inf
        ids = np.flatnonzero((lo <= stamps) & (stamps <= hi))
        T = np.linalg.inv(gravity(c['body']))
        pos = xyz[ids] @ T[:3, :3].T + T[:3, 3]
        dist = np.linalg.norm(pos, axis=1)
        keep = dist < 15.
        # A landmark used by the layout solver cannot independently support it.
        # Exclude medians near *any* of its upright footprints, regardless of z.
        if c['objects']:
            xy = np.array([x['xy'] for x in c['objects']])
            radii = np.array([max(.5, x['width'] / 2 + .2) for x in c['objects']])
            keep &= (np.linalg.norm(pos[:, None, :2] - xy, axis=2) > radii).all(axis=1)
        chosen = {}
        for j in np.argsort(dist, kind='stable'):
            if keep[j]:
                chosen.setdefault(obs[ids[j]][1], j)
                if len(chosen) == 40:
                    break
        idx = list(chosen.values())
        features = np.asarray([obs[ids[j]][3] for j in idx], dtype=np.float32)
        yield c['key'], (pos[idx], features)


def _distinct(scores):
    """Best cosine >= .8 and at least 10% closer than the next cosine distance."""
    idx = scores.argmax(axis=1)
    first = scores[np.arange(len(scores)), idx]
    second = np.partition(scores, -2, axis=1)[:, -2]
    return idx, (first >= .8) & (1 - first < .9 * (1 - second))


def _match(target, source, T):
    a, da = target
    b, db = source
    metrics = dict(ok=False, triangle=False, matches=0, near=0, edges=0)
    if min(len(a), len(b)) < 2:
        return metrics
    scores = np.clip(da @ db.T, -1., 1.)
    ab, ab_good = _distinct(scores)
    ba, ba_good = _distinct(scores.T)
    i = np.flatnonzero(ab_good & ba_good[ab] & (ba[ab] == np.arange(len(a))))
    j = ab[i]
    metrics['matches'] = len(i)
    predicted = b[j] @ T[:3, :3].T + T[:3, 3]
    near = np.linalg.norm(a[i] - predicted, axis=1) <= .5
    metrics['near'] = int(near.sum())
    if metrics['near'] < 2:
        return metrics

    # Require a long horizontal baseline in BOTH views; two parts on one
    # compact object are not two independent witnesses to a yaw estimate.
    def spans(points):
        xy = points[near, :2]
        return np.linalg.norm(xy[:, None] - xy, axis=2)

    left, right = spans(a[i]), spans(b[j])
    edges = (left >= 3.) & (right >= 3.) & (np.abs(left - right) <= .35)
    metrics.update(ok=bool(edges.any()), edges=int(edges.sum()) // 2,
                   triangle=bool(((edges @ edges) & edges).any()))
    return metrics


class Semantic:
    """Index the same saved sensor captures as E17, one drive at a time."""

    def __init__(self, job):
        root = job / 'data'
        self.maps = {}
        spaces = set()
        for name in ORDER:
            centres = read_run(root, name)['centres']
            frames = list(load_frames(root, name, job / 'surveys' / name))
            report = json.loads((root / name / 'features.json').read_bytes())
            if {f['id']: f['feature_hash'] for f in frames} != report['features']:
                raise ValueError('Different local feature extraction')
            spaces.update(f['feature_space_id'] for f in frames)
            for key, submap in _submaps(centres, frames):
                if key in self.maps:
                    raise ValueError('Duplicate centre key')
                self.maps[key] = submap
            del frames
        if len(spaces) != 1:
            raise ValueError('Mixed descriptor spaces')

    def assess(self, target_id, source_id, T_target_source):
        """Check a gravity-level source-to-target layout hypothesis without refitting."""
        T = np.asarray(T_target_source, dtype=float)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError('Expected finite 4x4 level transform')
        if target_id == source_id:
            raise ValueError('Cannot corroborate a frame with itself')
        return _match(self.maps[target_id], self.maps[source_id], T)
