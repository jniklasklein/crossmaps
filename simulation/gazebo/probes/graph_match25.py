"""E25. Causal verification over immutable snapshot pairs. No reference inputs.

Precomputing independent pair fits is equivalent to running each when the
later endpoint is released. Nothing is ranked against a full-drive gallery.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from full_data import file_hash, write
from graph_centres25 import schedule
from graph_corners20 import reciprocal
from graph_proposal19 import align
from graph_reverse20 import propose, upright_check
from graph_rules19 import quality, rigid, transform
from mv_roman_graph import proposal
from paired_metrics import gravity
from paired_prepare import CAMERA_FLU, ORDER


def load_runs(job, raw=False, received=False):
    runs, frames = {}, {}
    for name in ORDER:
        meta = json.loads((job/'data'/name/'index.json').read_bytes())
        path = job/'motion'/(name+'.npz')
        if file_hash(path) != meta['motion_hash'] or meta['name'] != name:
            raise ValueError('Motion mismatch')
        with np.load(path, allow_pickle=False) as data:
            t, release, elapsed, moved = (data[k] for k in ('t_ns', 'release_ns', 'elapsed_ns', 'T_local_camera'))
            poses = data['raw_camera'] if raw else moved
        idx = schedule(t, release, elapsed, moved)
        if received:
            with np.load(job/'receipt'/(name+'.npz'), allow_pickle=False) as rec:
                times = rec['elapsed_ns']
                if (not np.array_equal(rec['t_ns'], t) or times.shape != t.shape
                        or times.dtype.kind != 'i' or times[0] < 0 or np.any(np.diff(times) <= 0)):
                    raise ValueError('Invalid receipt clock')
        if idx != [c['index'] for c in meta['centres']]:
            raise ValueError('Centre schedule changed')
        body = poses @ CAMERA_FLU
        levels = np.stack([gravity(body[i]) for i in idx])
        keys = []
        for j, c in enumerate(meta['centres']):
            i, key = c['index'], c['key']
            if (key != f'{name}_{i:05d}' or c['t'] != t[i] or c['release_ns'] != release[i]
                    or c['elapsed_ns'] != elapsed[i] or not np.array_equal(c['camera'], moved[i])):
                raise ValueError('Different centre')
            frames[key] = dict(c, camera=poses[i], level=levels[j], K=np.array(c['K']),
                               level_camera=np.linalg.inv(levels[j]) @ poses[i])
            if received:
                frames[key]['elapsed_ns'] = int(times[i])
            keys.append(key)
        runs[name] = dict(ids=keys, indices=np.array(idx), t=t,
                          elapsed=times if received else elapsed, body=body,
                          xyz=body[:, :3, 3], level=levels)
    return runs, frames


def requests(job, frames, until=None, received=False):
    dest = job/('received' if received else 'results')
    report = json.loads((dest/'blind.json').read_bytes())
    if received and report['clocks'] != {n:file_hash(job/'receipt'/(n+'.npz')) for n in ORDER}:
        raise ValueError('Changed sensor packet schedule')
    if report['sources'] != {n: file_hash(job/'data'/n/'index.json') for n in ORDER}:
        raise ValueError('Different camera bank')
    last = -1
    seen = set()
    for r in report['requests']:
        t = r['elapsed_ns']
        if until is not None and t > until:
            break
        q, k = r['keys']
        if (frames[q]['elapsed_ns'] != t or frames[k]['elapsed_ns'] > t or
                frames[q]['name'] != r['query'] or frames[k]['name'] != r['peer']
                or r['query'] == r['peer'] or t < last or (q, k) in seen):
            raise ValueError('Invalid request clock or repeat')
        seen.add((q, k))
        last = t
        yield q, k


def check_parts(c, group):
    for win in ('near', 'wide'):
        part = group[win]
        if (len(part['nodes']) != len(part['owners']) or len(part['nodes']) != len(part['support'])
                or any(not len(s) or min(s) < 0 or max(s) > c['index'] for s in part['support'])
                or any(owner[0] > c['index'] for owner in part['owners'])
                or np.any(part['index'] < 0) or np.any(part['index'] > c['index'])
                or len(part['index']) != len(part['desc']) or len(part['index']) != len(part['xyz'])):
            raise ValueError('Unreleased evidence or malformed snapshot')


def texture(a, b):
    # Pose maps b into a. Mutual nearest is local to these two released views.
    if min(len(a['xyz']), len(b['xyz'])) < 4:
        return None
    matches = reciprocal(a['desc'], b['desc'])
    if len(matches) < 4:
        return None
    x, y = matches[:, :2].astype(int).T
    i, j = a['index'][x], b['index'][y]
    fit = propose(a['xyz'][x], b['xyz'][y], i, j, matches[:, 2])
    if fit is None:
        return None
    T, keep, _ = fit
    _, span = upright_check(a['nodes'], b['nodes'], T)
    if len(keep) < 8 and span < 4.:
        return None
    return dict(T=T, count=len(keep), span=span,
                support=[np.unique(ids[keep]).tolist() for ids in (i, j)])


def landmark(a, b, small, row):
    # Narrow layout first. A broad graph must also beat its competitor
    # and keep pairwise spacing among all assigned vertices.
    if small:
        if min(len(a['nodes']), len(b['nodes'])) < 5:
            return None

        def objects(g):
            return [dict(xy=p[:2], width=p[3], height=p[4]) for p in g['nodes']]
        fit = proposal(objects(b), objects(a))
        if not fit['accepted']:
            return None
        best = fit['best']
        T = np.eye(4)
        T[:2, :2], T[:2, 3] = best['R'], best['t']
        y, x = np.asarray(best['pairs'], dtype=int).T
    else:
        if not quality(row) or row[10] > .18 or row[6]-row[7] <= 1:
            return None
        idx = row[11:].astype(int)
        x = np.flatnonzero(idx >= 0)
        y = idx[x]
        if not rigid(a['nodes'][x, :2], b['nodes'][y, :2]):
            return None
        T = transform(row)
    return dict(T=T, count=len(x), support=[
        sorted({int(k) for u in ids for k in g['support'][u]})
        for g, ids in ((a, x), (b, y))])


def fit_pairs(parts, pairs, lib, workers):
    if not pairs:
        return []
    used = sorted(set(k for pair in pairs for k in pair))
    ids = {key: i for i, key in enumerate(used)}
    # Single ABI call, independent graphs and no batch normalization.
    wide = align(lib, [parts[k]['wide']['nodes'] for k in used],
                 [(ids[a], ids[b]) for a, b in pairs], False)

    def verify(item):
        j, (a, b) = item
        A, B = parts[a], parts[b]
        return dict(keys=[a,b], texture=texture(A['near'], B['near']),
                    local=landmark(A['near'], B['near'], True, None),
                    graph=landmark(A['wide'], B['wide'], False, wide[j]))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(verify, enumerate(pairs)))


def bank(job, raw, frames):
    from graph_parts25 import load
    parts = {key: v for n in ORDER for key, v in load(job, n, raw=raw).items()}
    if set(parts) != set(frames):
        raise ValueError('Incomplete snapshots')
    for k, item in parts.items():
        check_parts(frames[k], item)
    return parts


def predict(job, lib, workers, raw=False, until=None, received=False):
    cv2.setNumThreads(1)
    _, frames = load_runs(job, raw, received)
    pairs = list(requests(job, frames, until, received))
    parts = bank(job, raw, frames)
    rows = fit_pairs(parts, pairs, lib, workers)
    return dict(raw=raw, order=file_hash(job/('received' if received else 'results')/'blind.json'),
                library=file_hash(lib), predictions=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('lib', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--raw', action='store_true')
    cli.add_argument('--received', action='store_true')
    cli.add_argument('--workers', type=int, default=3)
    args = vars(cli.parse_args())
    out = args.pop('out')
    result = predict(**args)
    write(out, result)
    print(len(result['predictions']), 'requests frozen')
