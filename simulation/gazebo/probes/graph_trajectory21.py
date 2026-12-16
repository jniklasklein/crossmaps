"""E21 Outdoor: estimate trajectories from E20 blind confirmations, then score.

The graph and its initialization never receive labels or a list of true
overlaps. One transform aligns all drives, even if a single drive drifts.
This is a new shared backend experiment, not a replay of Kimera-RPGO.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2
from evo.core import geometry, sync
import gtsam as gt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from full_data import file_hash, write
from full_rescue import Bank
from graph_blind20 import combine, read_predictions, search, variants
from graph_rules19 import seed_arms
from kimera_score import reference
from paired_metrics import gravity
from paired_prepare import CAMERA_FLU, ORDER
from paired_score import centre_prediction


LOCAL = 'near_adaptive_fixed_near'
PAIR = ('acl_jackal2', 'sparkal1')


def accepted(bank, decisions, ranking='global'):
    """All completed E20 proofs in fixed request order, not individual fits."""
    events = []
    for row in bank.blind['links']:
        lane = row['query'], row['peer']
        order = list(map(tuple, row['order'][ranking]))
        branches = {k: decisions[ranking][k][lane] for k in ('e19', LOCAL)}
        proofs = combine(branches, 'e19', order, LOCAL)
        for A, B, l, r, channel in proofs:
            events.append((order.index(r), channel, order.index(l), lane, l, r, A, B))
    return sorted(events, key=lambda x: x[:4])


def constraints(centres, events, names, first=False):
    """Deduplicate centre pairs, including repeated proofs and reciprocal requests."""
    seen, pairs, edges = set(), set(), {}
    count = 0
    for _, channel, _, lane, l, r, A, B in events:
        if not set(lane).issubset(names) or (first and lane in seen):
            continue
        count += 1
        seen.add(lane)
        pairs.add(frozenset(lane))
        for (q, t), pose in ((l, A), (r, B)):
            if (centres[q]['name'], centres[t]['name']) != lane:
                raise ValueError('Different camera owner')
            if frozenset((t, q)) in edges:
                continue
            Z = centre_prediction(pose, centres[t]['level_camera'], centres[q]['level_camera'])
            edges[frozenset((t, q))] = t, q, Z, channel
    return list(edges.values()), dict(proofs=count, lanes=len(seen), drive_pairs=len(pairs),
                                     loop_edges=len(edges), local_edges=sum(e[3] for e in edges.values()))


def read_motion(job, name, run):
    path = job/'data'/name/'motion.npz'
    if file_hash(path) != run['motion_hash']:
        raise ValueError('Different odometry')
    with np.load(path, allow_pickle=False) as data:
        stamps, body = data['t_ns'], data['T_local_camera'] @ CAMERA_FLU
    nodes = run['centres']
    indices = np.array([c['index'] for c in nodes])
    if (not np.array_equal(stamps, run['stamps']) or not np.all(np.diff(stamps) > 0)
            or not np.array_equal(stamps[indices], [c['t'] for c in nodes])
            or not np.allclose(body[indices], [c['body'] for c in nodes], atol=1e-8)):
        raise ValueError('Missing or inconsistent motion records')
    return dict(t=stamps, xyz=body[:, :3, 3], indices=indices,
                level=np.stack([gravity(c['body']) for c in nodes]),
                ids=[c['key'] for c in nodes])


def initialize(motion, edges, names):
    """Sensor-only spanning tree: earliest available proof connecting another run."""
    poses = {key: T for n in names for key, T in zip(motion[n]['ids'], motion[n]['level'])}
    owners = {key: n for n in names for key in motion[n]['ids']}
    origins = {names[0]: np.eye(4)}
    while len(origins) < len(names):
        for i, j, Z, _ in edges:
            u, v = owners[i], owners[j]
            if (u in origins) == (v in origins):
                continue
            L = poses[i] @ Z @ np.linalg.inv(poses[j])
            if u in origins:
                origins[v] = origins[u] @ L
            else:
                origins[u] = origins[v] @ np.linalg.inv(L)
            break
        else:
            return None
    return {k: origins[owners[k]] @ T for k, T in poses.items()}


def sigmas(metres, degrees):
    return gt.noiseModel.Diagonal.Sigmas(np.repeat([np.deg2rad(degrees), metres], 3))


def optimize(motion, edges, names, initial, anchor):
    """Gravity-levelled odometry. GTSAM Pose3 residuals, not planar GT scoring."""
    graph = gt.NonlinearFactorGraph()
    guess = gt.Values()
    indices = {k: i for i, k in enumerate(initial)}
    for k, T in initial.items():
        guess.insert(indices[k], gt.Pose3(T))
    pin = indices[anchor]
    graph.add(gt.PriorFactorPose3(pin, guess.atPose3(pin), gt.noiseModel.Isotropic.Sigma(6, 1e-5)))
    odo = sigmas(.10, .5)
    loop = gt.noiseModel.Robust.Create(gt.noiseModel.mEstimator.Huber.Create(1.345),
                                       sigmas(1., 2.))
    for n in names:
        ids = motion[n]['ids']
        for k, (a, b) in enumerate(zip(ids, ids[1:])):
            rel = np.linalg.inv(motion[n]['level'][k]) @ motion[n]['level'][k+1]
            graph.add(gt.BetweenFactorPose3(indices[a], indices[b], gt.Pose3(rel), odo))
    for i, j, Z, _ in edges:
        graph.add(gt.BetweenFactorPose3(indices[i], indices[j], gt.Pose3(Z), loop))
    params = gt.LevenbergMarquardtParams()
    params.setMaxIterations(200)
    params.setRelativeErrorTol(1e-10)
    params.setAbsoluteErrorTol(1e-10)
    solver = gt.LevenbergMarquardtOptimizer(graph, guess, params)
    result = solver.optimize()
    if not np.isfinite(graph.error(result)) or graph.error(result) > graph.error(guess) + 1e-8:
        raise ValueError('Optimization failure')
    return {k: result.atPose3(i).matrix() for k, i in indices.items()}


def dense_xyz(run, fitted):
    """Interpolate corrections, not chords. Keep wheel motion through turns."""
    raw, idx, stamps = run['xyz'], run['indices'], run['t']
    nodes = np.stack([fitted[k] for k in run['ids']])
    correction = nodes @ np.linalg.inv(run['level'])
    # Express correction as a world rotation plus the correction at the local
    # position. Blend transformed observations to avoid data-dependent lever arms.
    t = stamps - stamps[0]
    knots = t[idx]
    rot = Slerp(knots, Rotation.from_matrix(correction[:, :3, :3]))(np.minimum(t, knots[-1]))
    def interpolate(points):
        return np.column_stack([np.interp(t, knots, row) for row in points.T])
    return interpolate(nodes[:, :3, 3]) + rot.apply(raw - interpolate(raw[idx]))


def solve(bank, motion, events, names, first=False, anchor=None):
    loops, stats = constraints(bank.centres, events, names, first)
    stats['odometry_edges'] = sum(len(motion[n]['ids']) - 1 for n in names)
    init = initialize(motion, loops, names)
    if init is None:
        return stats, None
    anchor = anchor or motion[names[0]]['ids'][0]
    adjusted = optimize(motion, loops, names, init, anchor)
    return stats, {tag: {n: dense_xyz(motion[n], values) for n in names}
                   for tag, values in [('tree', init), ('pgo', adjusted)]}


def associations(run, ref, mode):
    """Match within 100 ms. Separate ROMAN-style endpoint padding sensitivity."""
    t = run['t']
    a = np.arange(len(t)) if mode == 'dense' else run['indices']
    b = np.arange(len(ref.times))
    x, y = t[a], ref.times
    if mode == 'padded':
        head, end = min(x[0], y[0]), max(x[-1], y[-1])
        def pad(clock, ids):
            if head < clock[0]:
                clock, ids = np.r_[head, clock], np.r_[ids[0], ids]
            if end > clock[-1]:
                clock, ids = np.r_[clock, end], np.r_[ids, ids[-1]]
            return clock, ids
        x, a = pad(x, a)
        y, b = pad(y, b)
    # Exact integer times avoid cancellation at Unix timestamps.
    if mode != 'dense':
        i, j = sync.matching_time_indices((x - x[0])*1e-9, (y - x[0])*1e-9, max_diff=.1)
    else:
        hi = np.searchsorted(y, x).clip(1, len(y)-1)
        nearest = np.where(abs(y[hi]-x) < abs(y[hi-1]-x), hi, hi-1)
        i = np.flatnonzero(abs(y[nearest]-x) <= 100_000_000)
        j = nearest[i]
    if not len(i):
        raise ValueError('No matched timestamps')
    return a[i], ref.xyz[b[j]], len(x)


def ate(est, matched):
    """One rigid fit across the entire selected group, no scale adjustment."""
    X = np.vstack([v[matched[k][0]] for k, v in est.items()])
    Y = np.vstack([matched[k][1] for k in est])
    R, p, _ = geometry.umeyama_alignment(X.T, Y.T, with_scale=False)
    error = np.linalg.norm(X @ R.T + p - Y, axis=1)
    if not np.isfinite(error).all():
        raise ValueError('Invalid ATE')
    return dict(n=len(X), missing=sum(matched[k][2] for k in est)-len(X),
                rms_m=round(float(np.sqrt(np.mean(error**2))), 6))


def report(solved, labels):
    stats, predictions = solved
    if predictions is None:
        return dict(**stats, status='disconnected')
    return dict(**stats, status='connected',
                **{mode: {tag: ate(p, targets) for tag, p in predictions.items()}
                   for mode, targets in labels.items()})


def evaluate(job, flags, folder, structure, neighbours, work, labels):
    cv2.setNumThreads(1)
    bank = Bank(job)
    e18 = seed_arms(bank, flags, structure, neighbours)['e18']
    rows = read_predictions(work/'near.npz', bank, 15, work/'corners.npz')
    decisions = search(job, bank, folder, e18, {'near_adaptive': variants(rows)['adaptive']})
    events = accepted(bank, decisions)
    motion = {n: read_motion(job, n, bank.runs[n]) for n in ORDER}
    solves = {}
    for key, names in [('all', ORDER), ('outdoor_1_2_inferred', PAIR)]:
        solves[key] = solve(bank, motion, events, names)
        solves[key+'_first'] = solve(bank, motion, events, names, first=True)
        solves[key+'_e19'] = solve(bank, motion, [e for e in events if e[1] == 0], names)
        solves[key+'_anchor'] = solve(bank, motion, events, names, anchor=motion[names[-1]]['ids'][0])
    for names in combinations(ORDER, 2):
        if names != PAIR:
            solves['+'.join(names)] = solve(bank, motion, events, names)
    if (len(events) != 290 or solves['all'][0]['drive_pairs'] != 11 or
            solves['all'][0]['lanes'] != 21 or solves['all_e19'][0]['lanes'] != 17):
        raise ValueError('Different E20 blind decisions')

    # Scoring only, after every estimate is frozen.
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    matched = {mode: {n: associations(run, refs[n], mode) for n, run in motion.items()}
               for mode in ('sparse', 'dense', 'padded')}
    paths = [structure, neighbours, folder/'flat.npz', work/'near.npz', work/'corners.npz',
             *[flags/(f+'.npz') for f in ('views', 'parts', 'texture')]]
    return dict(inputs={**bank.hashes, **{p.name: file_hash(p) for p in paths}},
                runs={n: dict(motion=bank.runs[n]['motion_hash'], labels=file_hash(labels/(n+'.csv')),
                              samples=len(motion[n]['t']), nodes=len(motion[n]['ids']),
                              distance_m=round(float(geometry.arc_len(refs[n].xyz)), 6))
                      for n in ORDER},
                results={key: report(solved, matched) for key, solved in solves.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different E21 trajectory result')
        print('Reproduced E21 trajectory results.')
    else:
        write(out, result)
        print('Scored E21 trajectory results.')
