"""E20. Does withheld street texture choose the same pose as upright geometry?

Match over the entire 30 m neighbourhood before consulting the seed. Compare
the texture winner against incompatible texture fits. Occluded and missing
features give no evidence, not a veto. The check is not independent of
shared camera calibration, odometry or depth errors.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from full_data import file_hash
from full_rescue import Bank
from graph_proposal19 import local_graphs
from graph_rules19 import models, quality, transform
from mv_roman_landmarks import fit
from paired_metrics import gravity
from scene_witness import _Bank, _load, _spaced


def _neighbourhood(xyz, desc, index, vertices):
    keep = (xyz**2).sum(axis=1) < 30**2
    if len(vertices):
        keep &= cKDTree(vertices[:, :2]).query(xyz[:, :2], distance_upper_bound=.6)[0] >= .6
    return _Bank(xyz[keep], desc[keep], index[keep])


def banks(job, bank, cache, needed):
    raw = _load(job, cache)
    graph, _ = local_graphs(bank, job, 30)
    vertices = dict(zip(bank.centres, graph))
    for name, run in bank.runs.items():
        xyz, desc, index = (raw[name+'_'+k] for k in ('xyz', 'desc', 'index'))
        times = np.asarray(run['stamps'])[index]
        if np.any(np.diff(times) < 0):
            raise ValueError('Unsorted texture cache')
        for centre in run['centres']:
            key = centre['key']
            if key not in needed:
                continue
            pose = gravity(centre['body'])
            lo, hi = times.searchsorted([centre['t']-150*10**9, centre['t']+150*10**9+1])
            local = (xyz[lo:hi]-pose[:3, 3]) @ pose[:3, :3]
            yield key, _neighbourhood(local, desc[lo:hi], index[lo:hi], vertices[key])


def _ratio(gallery, query, i, j):
    """Compare with the best descriptor of a spatially different patch."""
    keep = np.zeros(len(i), bool)
    for s in range(0, len(i), 256):
        sl = slice(s, s+256)
        dots = query.root[j[sl]] @ gallery.root.T
        top = dots[np.arange(len(dots)), i[sl]]
        for row, close in enumerate(gallery.tree.query_ball_point(gallery.xyz[i[sl]], .75)):
            dots[row, close] = -np.inf
        runner = dots.max(axis=1)
        keep[sl] = (np.isfinite(runner) & (runner < np.minimum(1., top))
                    & ((1-top) <= .85**2 * (1-runner)))
    return keep


def matches(a, b):
    """Exact reciprocal RootSIFT over both archives, not seed-projected crops."""
    if min(len(a.xyz), len(b.xyz)) < 4:
        return np.empty(0, int), np.empty(0, int)
    best_b = np.empty(len(a.xyz), int)
    score_a = np.empty(len(a.xyz), np.float32)
    score_b = np.full(len(b.xyz), -np.inf, np.float32)
    for s in range(0, len(a.xyz), 512):
        sl = slice(s, s+512)
        dots = a.root[sl] @ b.root.T
        best_b[sl] = dots.argmax(axis=1)
        score_a[sl] = dots[np.arange(len(dots)), best_b[sl]]
        np.maximum(score_b, dots.max(axis=0), out=score_b)
    # Tied bests far apart fail the ratio check; nearby ties get one vote.
    i = np.flatnonzero((score_a >= .90) & (score_a == score_b[best_b]))
    i = i[_ratio(a, b, i, best_b[i])]
    i = i[_ratio(b, a, best_b[i], i)]
    keep = _spaced(a.xyz[i], b.xyz[best_b[i]], score_a[i])
    return i[keep], best_b[i[keep]]


def _complex(x):
    return x[:, 0] + 1j*x[:, 1]


def _displacement(r, t, other, centre):
    # Forward and inverse translation differences, at both observing origins.
    shift = np.maximum(abs(t-centre), abs(r.conjugate()*t-other.conjugate()*centre))
    angle = abs(np.angle(r*other.conjugate(), deg=True))
    return shift, angle


def consensus(x, y):
    """Vote for a levelled x -> y transform using every compatible long edge."""
    i, j = np.triu_indices(len(x), 1)
    a, b = _complex(x), _complex(y)
    dx, dy = a[j]-a[i], b[j]-b[i]
    keep = (abs(dx) >= 4.) & (abs(dy) >= 4.) & (abs(abs(dx)-abs(dy)) <= .6)
    if not keep.any():
        return None
    r = dy[keep] / dx[keep]
    r /= abs(r)
    i, j = i[keep], j[keep]
    t = ((b[i]+b[j])-r*(a[i]+a[j]))/2
    votes = np.empty(len(t), int)
    residual = np.empty(len(t))
    for s in range(0, len(t), 1024):
        sl = slice(s, s+1024)
        errors = abs(r[sl, None]*a+t[sl, None]-b)
        inside = errors <= .30
        votes[sl] = inside.sum(axis=1)
        residual[sl] = (errors**2 * inside).sum(axis=1)
    best = np.lexsort((residual, -votes))[0]
    ids = np.flatnonzero(abs(r[best]*a+t[best]-b) <= .30)
    if len(ids) < 4:
        return None
    rotation, centre = fit(x[ids, :2], y[ids, :2])
    winner = complex(*rotation[:, 0])
    centre = complex(*centre)
    ids = np.flatnonzero(abs(winner*a+centre-b) <= .30)
    shifts, angles = _displacement(r, t, winner, centre)
    rival = votes[(shifts > 1.30) | (angles > 6.)].max(initial=0)
    return winner, centre, ids, rival


def assess(target, source, pose):
    a, b = matches(target, source)
    same_height = abs(target.xyz[a, 2]-source.xyz[b, 2]) <= .75
    a, b = a[same_height], b[same_height]
    evidence = consensus(source.xyz[b], target.xyz[a])
    if evidence is None:
        return (False, False), 0, 0
    r, t, ids, rival = evidence
    views = min(len(np.unique(bank.index[indices[ids]]))
                for bank, indices in ((target, a), (source, b)))
    span = min(np.linalg.norm(p[:, None]-p, axis=2).max(initial=0)
               for p in (target.xyz[a[ids], :2], source.xyz[b[ids], :2]))
    shift, angle = _displacement(r, t, complex(*pose[:2, 0]), complex(*pose[:2, 3]))
    ok = len(ids) >= 4 and len(ids) > rival+1 and views >= 2 and span >= 4. and angle <= 3.
    return (ok and shift <= .18, ok and shift <= .65), len(ids), rival


def predict(job, folder, out, cache):
    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    bank = Bank(job)
    rows, _ = models(folder, bank, 'flat')
    indices = [i for i, row in rows.items() if quality(row)]
    needed = {key for i in indices for key in bank.keys[i]}
    features = dict(banks(job, bank, cache, needed))
    flags, support, rival = [], [], []
    for n, i in enumerate(indices, 1):
        a, b = bank.keys[i]
        keep, count, other = assess(features[a], features[b], transform(rows[i]))
        flags.append(keep)
        support.append(count)
        rival.append(other)
        if n % 100 == 0 or n == len(indices):
            print('texture', n, '/', len(indices), round(time.monotonic()-start, 1), 's', flush=True)
    with out.open('xb') as f:
        np.savez_compressed(f, hashes=json.dumps(bank.hashes), flat=file_hash(folder/'flat.npz'),
                            indices=np.asarray(indices, int), flags=np.asarray(flags, bool).reshape(-1, 2),
                            support=np.asarray(support, int), rival=np.asarray(rival, int))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'folder', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--cache', type=Path)
    predict(**vars(parser.parse_args()))
