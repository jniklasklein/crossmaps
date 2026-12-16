"""Audit E16 prediction coverage and score paired outdoor registration separately from PR."""
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np

from kimera_trial import CAP
from paired_cohort import make
from paired_metrics import grade, heading_bins, place_auc
from paired_objects import read_run
from paired_prepare import ORDER, dumps

OBJECTS = ('layout', 'pre_gate', 'clipper', 'gravity')
VISUAL = ('direct', 'sg_pnp', 'sg_direction')


def centre_prediction(T, a, b, scale_truth=None):
    """Camera-to-camera → level submap centres. GT norm ONLY for the oracle arm."""
    if T is None:
        return None
    pose = np.array(T, dtype=float, copy=True)
    if scale_truth is not None:
        cam_gt = np.linalg.inv(a) @ scale_truth @ b
        if not np.isclose(np.linalg.norm(pose[:3, 3]), 1.):
            raise ValueError('Expected translation direction')
        pose[:3, 3] *= np.linalg.norm(cam_gt[:3, 3])
    return a @ pose @ np.linalg.inv(b)


def audit(prediction, cohort, required, methods):
    inputs = {k: v['sha256'] for k, v in cohort['runs'].items()}
    if prediction['inputs'] != inputs:
        raise ValueError('Changed sensor data')
    rows = {tuple(r['keys']): r['fits'] for r in prediction['rows']}
    if set(rows) != required or len(rows) != len(prediction['rows']):
        raise ValueError('Duplicate, missing or extra predictions')
    for fits in rows.values():
        if set(fits) != set(methods):
            raise ValueError('Unpaired methods')
        for v in fits.values():
            if v['T'] is not None:
                pose = np.array(v['T'])
                if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                        not np.allclose(pose[3], [0, 0, 0, 1]) or
                        not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
                        or np.linalg.det(pose[:3, :3]) < 0):
                    raise ValueError('Invalid transformation')
    costs = prediction['traffic']
    if ([tuple(r['runs']) for r in costs] != list(combinations(inputs, 2)) or
            not all(0 < r['archive'] <= r['bytes'] <= CAP for r in costs)):
        raise ValueError('Invalid wire costs')
    return rows


def recognition(all_fits, known, cohort):
    keys = [r['key'] for run in cohort['runs'].values() for r in run['centres']
            if r['key'] in known]
    lookup = {k: i for i, k in enumerate(keys)}
    dist = np.full((len(keys), len(keys)), np.nan)
    matrices = {k: np.zeros_like(dist) for k in OBJECTS}
    for (a, b), fits in all_fits.items():
        if a not in lookup or b not in lookup:
            continue
        i, j = lookup[a], lookup[b]
        dist[i, j] = dist[j, i] = np.linalg.norm(known[a][:3, 3] - known[b][:3, 3])
        for k, m in matrices.items():
            m[i, j] = m[j, i] = fits[k]['n']
    # One unordered comparison per pair. Far proposals are NOT map merges.
    far = np.triu(dist >= 30., 1)
    valid = np.flatnonzero((dist < 10.).any(axis=1))
    out = {}
    for k, m in matrices.items():
        misses = [keys[i] for i in valid if not m[i, valid].any()]
        out[k] = dict(**place_auc(dist, m), far=int(far.sum()), zero_keys=misses,
                      far_returned=int(np.sum(far & (m > 0))))
    return out


def score(root, labels, folder, out):
    cohort = json.loads((folder/'cohort.json').read_bytes())
    # JSON list/array normalization also makes reordering visible.
    names = list(cohort['runs'])
    regenerated, known = make(root, labels, names)
    if json.loads(dumps(regenerated)) != cohort:
        raise ValueError('Cohort mismatch')
    selected = [r['keys'] for r in cohort['selected']]
    if json.loads((folder/'pairs.json').read_bytes()) != selected:
        raise ValueError('Changed requests')
    runs = [read_run(root, name) for name in names]
    centres = {c['key']: c for run in runs for c in run['centres']}
    expected = {(a['key'], b['key']) for r, s in combinations(runs, 2)
                for a in r['centres'] for b in s['centres']}
    groups = {}
    for kind, required, methods in [('objects', expected, OBJECTS),
                                    ('images', set(map(tuple, selected)), VISUAL)]:
        path = folder / (kind+'.json')
        groups[kind] = audit(json.loads(path.read_bytes()), cohort, required, methods)
    retrieval = recognition(groups['objects'], known, cohort)
    scores = {}
    for k in (*OBJECTS, *VISUAL):
        rows = []
        for i, j in selected:
            truth = np.linalg.inv(known[i]) @ known[j]
            if k in VISUAL:
                T = groups['images'][i, j][k]['T']
                T = centre_prediction(T, centres[i]['level_camera'], centres[j]['level_camera'],
                                      truth if k == 'sg_direction' else None)
            else:
                T = groups['objects'][i, j][k]['T']
            rows.append(dict(keys=[i, j], **grade(truth, T)))
        got = sum(r['m'] is not None for r in rows)
        strict = sum(r['ok'] and r['m'] <= .1 for r in rows)
        bins = heading_bins(rows)
        scores[k] = dict(bins=bins, estimates=got, strict=strict, rows=rows)
        print(k, 'returned', got, [bins[g]['passed'] for g in ('same','cross','opposite')],
              'macro', bins['macro'], 'strict', strict)
    for k, r in retrieval.items():
        print(k, r['queries'], r['auc'], r['positive_only_auc'], r['zero_top'])
    checksums = {name: sha256((folder/name).read_bytes()).hexdigest()
                 for name in ('pairs.json', 'cohort.json', 'images.json', 'objects.json')}
    with out.open('x') as stream:
        json.dump(dict(checksums=checksums, scores=scores, retrieval=retrieval), stream,
                  indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'labels', 'folder', 'out'):
        cli.add_argument(key, type=Path)
    score(**vars(cli.parse_args()))
