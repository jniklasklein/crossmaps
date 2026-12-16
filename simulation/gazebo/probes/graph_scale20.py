"""E20 sensitivity: calibrate wheel travel from same-drive static depth corners.

The cached camera points include the nominal body translation. Preserve the
camera lever arm, calibration and rotations. Shift the vehicle displacement
alone to remove apparent translation of the *same* static point. This tests
wheel scale relative to measured depth, not absolute scale or motion truth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from full_dense import _Drive
from paired_prepare import CAMERA_FLU, ORDER
from scene_witness import _load, _spaced


def match(a, b):
    """Reciprocal descriptor test before any geometry filtering."""
    if min(len(a), len(b)) < 2:
        return np.empty(0, int), np.empty(0, int)
    dots = a @ b.T
    j = dots.argmax(axis=1)
    i = np.arange(len(a))
    top = dots[i, j]
    ii = dots.argmax(axis=0)
    dots[i, j] = -np.inf
    # Compute column runner-ups separately: removing all row maxima
    # would hide potential descriptor collisions in the other direction.
    runner_a = dots.max(axis=1)
    dots[i, j] = top
    dots[ii, np.arange(len(b))] = -np.inf
    runner = np.maximum(runner_a, dots.max(axis=0)[j])
    ok = ((ii[j] == i) & (top >= .90) & (runner < np.minimum(1., top))
          & ((1-top) <= .85**2*(1-runner)))
    return i[ok], j[ok]


def vote(d, x, y, score):
    """One vote per exposure pair. d is *nominal* horizontal body travel."""
    length = np.linalg.norm(d)
    if not .75 <= length <= 4.5:
        return None
    delta = y-x
    scale = 1-delta[:, :2] @ d / length**2
    lateral = abs(delta[:, :2] @ np.array([-d[1], d[0]])) / length
    keep = np.flatnonzero((lateral <= .20) & (abs(delta[:, 2]) <= .25) & (abs(scale-1) <= .25))
    keep = keep[_spaced(x[keep], y[keep], score[keep])]
    if len(keep) < 3:
        return None
    s = np.median(scale[keep])
    if np.median(abs(scale[keep]-s)) > .05:
        return None
    return float(s)


def observations(poses, stamps, xyz, desc, index):
    body = (poses @ CAMERA_FLU)[:, :2, 3]
    times = (stamps-stamps[0])*1e-9
    ids, start, count = np.unique(index, return_index=True, return_counts=True)
    if not np.all(np.diff(index) >= 0):
        raise ValueError('Unsorted cache')
    features = np.sqrt(desc.astype(np.float32)/np.maximum(1., desc.sum(axis=1, keepdims=True)))
    for k, i in enumerate(ids):
        left = slice(start[k], start[k]+count[k])
        for l in range(k+1, len(ids)):
            j = ids[l]
            if times[j]-times[i] > 8:
                break
            d = body[j]-body[i]
            if (not .75 <= np.linalg.norm(d) <= 4.5
                    or poses[i, :3, 2] @ poses[j, :3, 2] < np.cos(np.deg2rad(35))):
                continue
            right = slice(start[l], start[l]+count[l])
            a, b = match(features[left], features[right])
            if len(a) < 3:
                continue
            score = np.sum(features[left][a]*features[right][b], axis=1)
            s = vote(d, xyz[left][a], xyz[right][b], score)
            if s is not None:
                yield times[i], times[j], float(np.linalg.norm(d)), s


def summarize(votes, middle):
    result = {}
    for name, rows in (('all', votes), ('early', [r for r in votes if r[1] < middle]),
                       ('late', [r for r in votes if r[0] >= middle])):
        if not rows:
            result[name] = dict(count=0, scale=None)
            continue
        scale = np.array([r[3] for r in rows])
        s = float(np.median(scale))
        result[name] = dict(count=len(rows), scale=s, mad=float(np.median(abs(scale-s))))
    if result['late']['count'] and result['early']['count']:
        for side, test in [('late', 'early'), ('early', 'late')]:
            held = [r for r in votes if (r[0] >= middle if side == 'late' else r[1] < middle)]
            for k, s in [('raw', 1.), ('corrected', result[test]['scale'])]:
                result[side][k+'_median_m'] = float(np.median([r[2]*abs(r[3]-s) for r in held]))
    return result


def calibrate(job, out, cache):
    cv2.setNumThreads(1)
    raw = _load(job, cache)
    results = {}
    for name in ORDER:
        drive = _Drive(job/'raw', job/'data', name)
        data = (raw[name+'_'+s] for s in ('xyz', 'desc', 'index'))
        votes = list(observations(drive.poses, drive.stamps, *data))
        results[name] = summarize(votes, (drive.stamps[-1]-drive.stamps[0])*.5e-9)
    with out.open('x') as f:
        json.dump(results, f, allow_nan=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--cache', type=Path)
    calibrate(**vars(parser.parse_args()))
