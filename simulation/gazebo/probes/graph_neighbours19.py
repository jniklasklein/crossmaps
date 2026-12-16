"""E19: challenge an existing pose with a physically disjoint landmark graph.

All centres in both drives are available offline. No reference, overlap labels,
appearance or orientation priors. Votes can share evidence across decisions.
A node is the horizontal position, width and observed height of a vertical
structure from RGB-D; no absolute ground elevation is available here.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from full_rescue import Bank
from paired_metrics import gravity


def _xy(p):
    """Planar points as complex numbers; multiplying by unit r rotates."""
    return p[..., 0] + 1j*p[..., 1]


def _agree(rotation, shift, target, source, i, j):
    """Transport both transforms to all four observation centres, not (0,0)."""
    dr = rotation[i] - rotation[j]
    dt = shift[i] - shift[j]
    # Reverse transform has translation -conj(rotation)*shift.
    back = rotation[j].conjugate()*shift[j] - rotation[i].conjugate()*shift[i]
    return ((abs(dr) <= 2*np.sin(np.deg2rad(3)/2))
            & (abs(dr*source[i] + dt) <= .65)
            & (abs(dr*source[j] + dt) <= .65)
            & (abs(dr.conjugate()*target[i] + back) <= .65)
            & (abs(dr.conjugate()*target[j] + back) <= .65))


def _edges(rotation, shift, target, source):
    """15 m submaps separated on each drive by another 75 cm minimum.

    Local tracks are stored at fixed odometric positions. This gap excludes
    every original node, including detections at both submap boundaries.
    """
    pts = np.column_stack([target.real, target.imag, source.real, source.imag])
    i, j = cKDTree(pts).query_pairs(60, p=np.inf, output_type='ndarray').T
    for centres in (target, source):
        d = abs(centres[i] - centres[j])
        ok = (d >= 30.75) & (d <= 60.)
        i, j = i[ok], j[ok]
    ok = _agree(rotation, shift, target, source, i, j)
    return zip(i[ok], j[ok])


def _nodes(a, b, pose):
    """Recheck 3D-derived node geometry without re-estimating the pose."""
    def attributes(c):
        return np.array([[*o['xy'], o['width'], o['height']] for o in c['objects']])
    left, right = attributes(a), attributes(b)
    if min(len(left), len(right)) < 3:
        return None
    x, y = left[:, :2], right[:, :2]
    moved = y @ pose[:2, :2].T + pose[:2, 3]
    distance = np.linalg.norm(x[:, None] - moved, axis=-1)
    # E13 width/height compatibility and final correspondence radius.
    delta = abs(left[:, None, 2:] - right[:, 2:])
    distance[(delta >= [.22, .45]).any(axis=2)] = np.inf
    chosen = []
    for i in np.argsort(distance.min(axis=1), kind='stable'):
        j = distance[i].argmin()
        if distance[i,j] > .35 or distance[:,j].argmin() != i:
            continue
        if all(np.linalg.norm(x[i]-x[k]) >= .75 and np.linalg.norm(y[j]-y[l]) >= .75
               for k,l in chosen):
            chosen.append((i,j))
    if len(chosen) < 3:
        return None
    i,j = np.array(chosen).T
    return tuple(points @ p[:2,:2].T + p[:2,3]
                 for points,p in ((x[i], gravity(a['body'])),(y[j], gravity(b['body']))))


def _broad(first, second):
    if first is None or second is None:
        return False
    for x,y in zip(first, second):
        nodes = np.vstack((x, y))
        width = np.linalg.svd(nodes-nodes.mean(0), compute_uv=False)[1]/np.sqrt(len(nodes))
        if width < .4:  # Same minor-axis spread as E13, over both neighbourhoods.
            return False
    return True


def _unambiguous(pairs, supported, motion):
    """A competing, independently supported graph using a shared centre vetoes."""
    by_centre = defaultdict(set)
    for i in supported:
        for key in pairs[i]:
            by_centre[key].add(i)
    for i in supported:
        a,b = pairs[i]
        if all(_agree(*motion, i, j) for j in by_centre[a] | by_centre[b] if i != j):
            yield i


def select(bank):
    runs = defaultdict(list)
    centres = bank.centres
    levels = {k:gravity(c['body']) for k,c in centres.items()}
    for idx in np.flatnonzero(np.isfinite(bank.raw[:,0,0])):
        a,b = bank.keys[idx]
        runs[centres[a]['name'],centres[b]['name']].append(idx)
    keep = np.zeros(len(bank.keys), dtype=bool)
    for indices in runs.values():
        pairs = [bank.keys[i] for i in indices]
        left = np.stack([levels[a] for a,b in pairs])
        right = np.stack([levels[b] for a,b in pairs])
        transforms = left @ bank.raw[indices] @ np.linalg.inv(right)
        motion = (_xy(transforms[:,:2,0]), _xy(transforms[:,:2,3]),
                  _xy(left[:,:2,3]), _xy(right[:,:2,3]))

        @lru_cache(maxsize=None)
        def nodes(i):
            a,b = pairs[i]
            return _nodes(centres[a], centres[b], bank.raw[indices[i]])

        supported = set()
        for i,j in _edges(*motion):
            if _broad(nodes(i), nodes(j)):
                supported.update((i,j))
        for i in _unambiguous(pairs, supported, motion):
            keep[indices[i]] = True
    return keep[bank.indices]


def predict(job, out):
    if out.exists():
        raise FileExistsError(out)
    bank = Bank(job)
    keep = select(bank)
    with out.open('xb') as f:
        np.savez_compressed(f, mode='neighbours', hashes=json.dumps(bank.hashes),
                            indices=bank.indices, flags=keep[:,None])
    print('neighbours', keep.sum(), '/', len(keep))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('out', type=Path)
    predict(**vars(parser.parse_args()))
