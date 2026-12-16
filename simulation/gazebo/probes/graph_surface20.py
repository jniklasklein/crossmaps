"""E20: does held-out depth favour this graph pose over nearby alternatives?

A separate spatial witness, not an independent sensor: both use local motion
and the same depth archive. No reference poses or retrieval order are needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from full_data import file_hash
from full_dense import _Drive
from full_rescue import Bank
from graph_proposal19 import local_graphs
from graph_rules19 import models, quality, transform
from graph_structure19 import _depth
from paired_metrics import gravity


CELL = .20
RADIUS = 30
SIDE = int(2 * RADIUS / CELL)
GRID = np.arange(SIDE ** 2)
XY = (np.c_[GRID // SIDE, GRID % SIDE] + .5) * CELL - RADIUS


def rays(xyz, index, origins):
    """Sparse near-camera-height ray tubes, built once in each local map.

    One ray per observed degree and camera. Require at least three returns
    in the sector. Use the third farthest, trimming 60 cm before the surface.
    Missing/short rays are unknown. This is a soft 2D free-space cue: no
    inference that an entire vertical volume was observed to be empty.
    """
    if len(index) != len(xyz) or np.any(np.diff(index) < 0):
        raise ValueError('Expected ordered depth points with camera owners')
    ranges = []
    owners = []
    ids, starts = np.unique(index, return_index=True)
    for i, block in zip(ids, np.split(xyz, starts[1:]) if len(ids) else ()):
        d = block - origins[i]
        p = d[(d[:, 2] > -.2) & (d[:, 2] < .8), :2]
        bins = np.rint(np.rad2deg(np.arctan2(p[:, 1], p[:, 0]))).astype(int) % 360
        lens = np.linalg.norm(p, axis=1)
        order = np.lexsort((-lens, bins))
        sectors, first, n = np.unique(bins[order], return_index=True, return_counts=True)
        a = np.deg2rad(sectors[n >= 3])
        limit = lens[order[first[n >= 3] + 2]] - .60
        if not len(limit) or limit.max() <= 0:
            continue
        r = np.arange(CELL / 2, limit.max(), CELL / 2)
        q, k = np.nonzero(r[None, :] < limit[:, None])
        ranges.append(origins[i, :2] + np.c_[np.cos(a), np.sin(a)][q] * r[k, None])
        owners.append(np.full(len(k), i, dtype=np.int32))
    if not ranges:
        return np.empty((0, 2)), np.empty(0, np.int32)
    return np.vstack(ranges), np.concatenate(owners)


def cells(xy):
    ij = np.floor((xy + RADIUS) / CELL).astype(np.int32)
    valid = np.all((ij >= 0) & (ij < SIDE), axis=-1)
    return np.where(valid, ij[..., 0] * SIDE + ij[..., 1], -1)


class Surface:
    def __init__(self, xyz, cleared, centres):
        # Exclude upright buffers on both maps; masked regions cast no vote.
        # Pad by half a cell diagonal so no input in a buffer gets counted.
        masked = np.sum(XY ** 2, axis=1) >= RADIUS ** 2
        if len(centres):
            masked |= cKDTree(centres).query(XY, distance_upper_bound=.6 + CELL / np.sqrt(2))[0] < np.inf
        high = xyz[(xyz[:, 2] >= -.2) & (xyz[:, 2] < 2.)]
        ids = cells(high[:, :2])
        valid = ids >= 0
        z = high[valid, 2]
        ids = ids[valid]
        zmin, zmax = np.full(len(GRID), np.inf), np.full(len(GRID), -np.inf)
        np.minimum.at(zmin, ids, z)
        np.maximum.at(zmax, ids, z)
        occupied = ((np.bincount(ids, minlength=len(GRID)) >= 4) &
                    (zmax - zmin >= .20) & ~masked)
        self.xy = XY[occupied]
        _, tiles, n = np.unique(np.floor(self.xy), axis=0, return_inverse=True,
                                return_counts=True)
        self.weight = 1. / n[tiles]
        distance = np.full(len(GRID), np.inf)
        if occupied.any():
            distance = CELL * distance_transform_edt(~occupied.reshape(SIDE, SIDE)).ravel()
        free = np.zeros(len(GRID) + 1, bool)
        free[cells(cleared)] = True
        # The last entry is reserved for points outside the grid.
        self.hit = np.r_[(distance <= .35) & ~masked, False]
        self.conflict = np.r_[free[:-1] & (distance >= .60) & ~masked, False]


def maps(job, bank, cache, keys):
    raw = _depth(job, cache)
    graphs, _ = local_graphs(bank, job, RADIUS)
    tracked = dict(zip(bank.centres, graphs))
    for name, run in bank.runs.items():
        poses = _Drive(job / 'raw', job / 'data', name).poses
        xyz, idx = raw[name + '_xyz'], raw[name + '_index']
        clear, views = rays(xyz, idx, poses[:, :3, 3])
        times = np.asarray(run['stamps'])
        td, tf = times[idx], times[views]
        for c in run['centres']:
            if c['key'] not in keys:
                continue
            pose = gravity(c['body'])
            span = [c['t'] - 150 * 10**9, c['t'] + 150 * 10**9 + 1]
            p = xyz[slice(*td.searchsorted(span))]
            f = clear[slice(*tf.searchsorted(span))]
            yield c['key'], Surface((p - pose[:3, 3]) @ pose[:3, :3],
                                    (f - pose[:2, 3]) @ pose[:2, :2],
                                    tracked[c['key']][:, :2])


# Counterfactual placements in target coordinates: same graph pose displaced
# along eight axes, or yaw perturbations about the midpoint of both centres.
_ANGLES = np.deg2rad(np.arange(0, 360, 45))
_SHIFTS = np.vstack([np.c_[np.cos(_ANGLES), np.sin(_ANGLES)] * r for r in (1, 2, 4)])
_THETA = np.deg2rad([-20, -10, 10, 20])
_ROTS = np.stack([np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                  for a in _THETA])


def placements(T):
    R, t = T[:2, :2], T[:2, 3]
    rotations = np.concatenate([np.repeat(R[None], 1 + len(_SHIFTS), axis=0), _ROTS @ R])
    offsets = np.vstack([t, t + _SHIFTS, .5 * (t + _ROTS @ t)])
    return rotations, offsets


def spans(points):
    """Support cannot all be on a single short or narrow facade."""
    if len(points) < 3:
        return False
    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2]
    length, width = np.ptp(points @ axes.T, axis=0)
    return length >= 6. and width >= 2.


def directional(target, source, rotations, offsets):
    moved = source.xy @ rotations.transpose(0, 2, 1) + offsets[:, None, :]
    idx = cells(moved)
    hit = target.hit[idx]
    # At most one spatial vote per one-metre tile, irrespective of how
    # many surface samples it contains. Unseen cells do not contradict.
    return (hit @ source.weight, target.conflict[idx] @ source.weight,
            spans(source.xy[hit[0]]))


def decide(hits, conflicts, spatial):
    """A strong score is needed on both drives, in addition to contrast."""
    net = np.min(hits - conflicts, axis=0)
    score, rival = net[0], net[1:].max()
    supported = bool(spatial and score >= 8)
    return score, rival, supported, bool(supported and score >= 1.2 * rival and score - rival > 1.)


def assess(a, b, T):
    R, t = placements(T)
    left = directional(a, b, R, t)
    right = directional(b, a, R.transpose(0, 2, 1), -np.einsum('ki,kij->kj', t, R))
    hits, conflicts, span = map(np.array, zip(left, right))
    score, rival, supported, keep = decide(hits, conflicts, span.all())
    _, _, _, positive = decide(hits, np.zeros_like(conflicts), span.all())
    return dict(score=score, rival=rival, support=hits[:, 0], conflicts=conflicts[:, 0],
                span=span, flags=keep, no_contrast=supported, no_free=positive)


def predict(job, folder, cache, out):
    if out.exists():
        raise FileExistsError(out)
    bank = Bank(job)
    rows, _ = models(folder, bank, 'flat')
    indices = [i for i, r in rows.items() if quality(r)]
    if not indices:
        raise ValueError('Empty E19 flat-quality cohort')
    keys = {k for i in indices for k in bank.keys[i]}
    surfaces = dict(maps(job, bank, cache, keys))
    results = []
    for i in indices:
        a, b = bank.keys[i]
        results.append(assess(surfaces[a], surfaces[b], transform(rows[i])))
    with out.open('xb') as f:
        np.savez_compressed(f, hashes=json.dumps(bank.hashes), flat=file_hash(folder / 'flat.npz'),
                            depth=file_hash(cache), indices=indices,
                            **{k: np.array([r[k] for r in results]) for k in results[0]})
    print(sum(r['flags'] for r in results), 'of', len(indices), 'supported')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'folder', 'cache', 'out'):
        parser.add_argument(key, type=Path)
    predict(**vars(parser.parse_args()))
