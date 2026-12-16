"""E23: estimate metric travel scale locally, freeze trajectories, then score.

The input points are RGB-D measurements transformed into their OWN drive's
uncalibrated world using wheel+IMU poses. They are not reference landmarks.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from evo.core import geometry
from scipy.spatial.distance import pdist

from full_data import file_hash, write
from graph_corners20 import reciprocal
from graph_trajectory21 import (Bank, ORDER, PAIR, accepted, associations, ate, constraints,
                                dense_xyz, initialize, optimize, read_motion, read_predictions,
                                reference, search, seed_arms, variants)
from scene_witness import _load


def estimate_step(a, b, d):
    """For static points: b-a + (s-1)*d = 0. No correction to the depth ray."""
    if len(a) < 3 or np.linalg.norm(d) < 1.:
        return None
    diff = b - a
    excess = (diff @ d) / (d @ d)
    off_axis = np.linalg.norm(diff - excess[:, None] * d, axis=1)
    keep = (off_axis <= .15) & (np.abs(excess) <= .25)
    if keep.sum() < 3 or min(pdist(a[keep]).max(), pdist(b[keep]).max()) < .4:
        return None
    return float(1 - np.median(excess[keep]))


def votes(run, points, desc, index, shuffle=False, step=None):
    if not np.all(np.diff(index.astype(np.int64)) >= 0) or not np.isfinite(points).all():
        raise ValueError('Unordered or invalid views')
    rng = np.random.default_rng(23)
    features = desc.astype(np.float32)
    root = np.sqrt(features / np.maximum(1., features.sum(axis=1, keepdims=True)))
    frames, starts = np.unique(index, return_index=True)
    offsets = np.r_[starts, len(index)]
    rows = []
    for k, (i, j) in enumerate(zip(frames, frames[1:])):
        d = run['xyz'][j] - run['xyz'][i]
        if np.linalg.norm(d) < 1.:
            continue
        u, v, w = offsets[k:k+3]
        matches = reciprocal(root[u:v], root[v:w])
        x, y = matches[:, :2].astype(int).T
        if shuffle:
            y = rng.permutation(w-v)[y]
        a, b = points[u+x], points[v+y]
        s = estimate_step(a, b, d) if step is None else step(a, b, d, i, j)
        if s is not None:
            rows.append((int(i), int(j), s))
    return rows


def estimate(rows):
    if len(rows) < 10:
        return dict(n=len(rows), scale=1., fallback=True)
    ratios = [r[2] for r in rows]
    return dict(n=len(rows), scale=float(np.median(ratios)), fallback=False,
                iqr=np.percentile(ratios, [25, 75]).tolist())


def calibrate(run, points, desc, index):
    good = votes(run, points, desc, index)
    t = run['t'] - run['t'][0]
    def between(lo, hi):
        return estimate([r for r in good if t[r[0]] >= lo*t[-1] and t[r[1]] < hi*t[-1]])
    return dict(local=estimate(good), quarter=between(0., .25), first=between(0., .5),
                second=between(.5, 2.), shuffled=estimate(votes(run, points, desc, index, True)))


def rescale(run, scale):
    if not .75 <= scale <= 1.25:
        raise ValueError('Out of bounds')
    xyz = run['xyz']
    corrected = xyz[0] + (xyz - xyz[0]) * scale
    level = run['level'].copy()
    level[:, :3, 3] = corrected[run['indices']]
    return dict(run, level=level, xyz=corrected)


def predict(motion, centres, events, estimates, names):
    loops, stats = constraints(centres, events, names)
    init = initialize(motion, loops, names)
    if init is None:
        raise ValueError('Disconnected baseline')
    scales = {k: {n: estimates[n][k]['scale'] for n in names} for k in estimates[names[0]]}
    scales['transfer'] = {n: float(np.median([scales['local'][m] for m in names if m != n]))
                          for n in names}
    predictions = {}
    for key, factors in dict(original={n: 1. for n in names}, **scales).items():
        local = {n: rescale(motion[n], factors[n]) for n in names}
        fitted = optimize(local, loops, names, init, local[names[0]]['ids'][0])
        predictions[key] = {n: dense_xyz(local[n], fitted) for n in names}
    return stats, predictions, scales['transfer']


def local_shape(run, target, factor):
    """Separate post-hoc diagnostics. Similarity fit does NOT enter the PGO."""
    ids, y, _ = target
    x = run['xyz'][ids]
    def fit(points, scaling=False):
        R, p, c = geometry.umeyama_alignment(points.T, y.T, with_scale=scaling)
        rms = np.linalg.norm(c*points @ R.T + p - y) / np.sqrt(len(y))
        return round(float(rms), 6), round(float(c), 6)
    chord = lambda z: np.linalg.norm(np.diff(z, axis=0), axis=1)
    # Exclude non-consecutive centres spanning missing matches.
    mask = np.diff(np.searchsorted(run['indices'], ids)) == 1
    ratio = chord(x)[mask].sum()/chord(y)[mask].sum()
    ideal, scale = fit(x, True)
    return dict(n=len(ids), consecutive=int(mask.sum()), chord_ratio=round(float(ratio), 6),
                rigid_raw_m=fit(x)[0], rigid_calibrated_m=fit(x*factor)[0],
                similarity_diagnostic_m=ideal, similarity_diagnostic_scale=scale)


def evaluate(job, flags, folder, structure, neighbours, work, labels, baseline, anchors,
             calibration=calibrate):
    cv2.setNumThreads(1)
    bank = Bank(job)
    paths = [structure, neighbours, folder/'flat.npz', work/'near.npz', work/'corners.npz',
             *[flags/(f+'.npz') for f in ('views', 'parts', 'texture')]]
    inputs = {**bank.hashes, **{p.name: file_hash(p) for p in paths}}
    seed = seed_arms(bank, flags, structure, neighbours)['e18']
    rows = read_predictions(work/'near.npz', bank, 15, work/'corners.npz')
    events = accepted(bank, search(job, bank, folder, seed,
                                   {'near_adaptive': variants(rows)['adaptive']}))
    motion = {n: read_motion(job, n, bank.runs[n]) for n in ORDER}
    if any(bank.runs[n]['local'] != 'wheel+IMU' for n in ORDER):
        raise ValueError('Not wheel motion')
    raw = _load(job, anchors)
    estimates = {n: calibration(dict(motion[n], owner=n), raw[n+'_xyz'], raw[n+'_desc'], raw[n+'_index'])
                 for n in ORDER}
    archive = baseline.parents[1]/'object-guided-kimera-crosscheck-20261216'/'scales.json'
    old = json.loads(archive.read_bytes())
    for n in ORDER:
        estimates[n]['e20'] = old[n]['all']
    runs = {'all': ORDER, 'outdoor_1_2_inferred': PAIR}
    frozen = {key: predict(motion, bank.centres, events, estimates, names)
              for key, names in runs.items()}

    # Predictions including the fallback controls are frozen before scoring.
    prior = json.loads(baseline.read_bytes())
    if inputs != prior['inputs'] or any(file_hash(labels/(n+'.csv')) != prior['runs'][n]['labels']
                                        or bank.runs[n]['motion_hash'] != prior['runs'][n]['motion']
                                        for n in ORDER):
        raise ValueError('Different inputs')
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    targets = {mode: {n: associations(motion[n], refs[n], mode) for n in ORDER}
               for mode in ('sparse', 'dense')}
    shapes = {n: local_shape(motion[n], targets['sparse'][n], estimates[n]['local']['scale'])
              for n in ORDER}
    result = {}
    for key, (stats, preds, transfer) in frozen.items():
        scores = {tag: {mode: ate(pred, y) for mode, y in targets.items()}
                  for tag, pred in preds.items()}
        control = prior['results'][key]
        if (any(control[k] != v for k, v in stats.items()) or
                any(scores['original'][m] != control[m]['pgo'] for m in targets)):
            raise ValueError('Baseline did not reproduce')
        result[key] = dict(stats=stats, transfer=transfer, scores=scores)
    return dict(baseline_sha256=file_hash(baseline), anchors_sha256=file_hash(anchors),
                e20_sha256=file_hash(archive), estimates=estimates, shapes=shapes, results=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'baseline', 'anchors'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different diagnostic')
        print('Reproduced E23 scale results.')
    else:
        write(out, result)
        print('Scored E23 scale results.')
