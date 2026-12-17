"""Common E27 RGB-D proof and final camera trajectory, independent of ranking.

Each measurement maps a query camera into a peer camera. Only released
single-camera fits are admissible here (no overlapping submap evidence).
The proof graph is causal. The pose fit is a *final* estimate and never
feeds back into either search or decisions.
"""
from collections import defaultdict

import cv2
import numpy as np

from benchmark_alignment import Trial
from collab_geometry import valid_transform
from full_fusion import CONFIG
from graph_cycle20 import links, scheduled_hits
from graph_stream25 import components
from graph_trajectory21 import initialize, optimize


def _proofs(data, rows):
    lanes = defaultdict(dict)
    views = {}
    last = -np.inf
    for i, (q, t, T) in enumerate(rows):
        a, b = data[q], data[t]
        if a['clock'] < last or b['clock'] > a['clock']:
            raise ValueError('Out-of-order query or unreleased target')
        last = a['clock']
        lane = a['name'], b['name']
        if lane[0] == lane[1] or (q, t) in lanes[lane]:
            raise ValueError('Duplicate or same-owner measurement')
        lanes[lane][q, t] = i
        for key in (q, t):
            if key not in views:
                # Same 64x48 brightness-normalized view gate as E25.
                frame = data[key]
                gray = cv2.resize(cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY),
                                  (64, 48)).astype(np.float32)
                views[key] = dict(T_local_camera=frame['pose'],
                                  _view_thumbnail=(gray-float(gray.mean()))/max(10., float(gray.std())))

    events = []
    trial = Trial(CONFIG, 'global', {})
    for indices in lanes.values():
        # E25's RGB-D rule. links is pairwise, with no global statistics.
        # A proof exists only at the later request; never pool directions.
        fits = {key: rows[i][2] for key, i in indices.items()}
        edges = links(fits, dict.fromkeys(fits, ()), views, trial)
        for a, b in scheduled_hits(list(fits), edges['local', 'reuse']):
            events.append(dict(earlier=indices[a], now=indices[b]))
    return sorted(events, key=lambda e: (e['now'], e['earlier']))


def _factors(rows, proofs):
    edges = {}
    for event in proofs:
        for i in (event['earlier'], event['now']):
            q, t, T = rows[i]
            # Between(t, q) predicts inv(world_from_t) @ world_from_q.
            edges.setdefault(frozenset((t, q)), (t, q, T, 'rgbd'))
    return list(edges.values())


def solve(frames, rows):
    """Use one session per robot, nondecreasing arrival_s (ties co-released).

    rows are (query id, peer id, T_peerCamera_queryCamera), in request order,
    after any veto. Proof indices refer to exactly these rows. Returned poses
    are camera-to-component transforms, not globally comparable if disconnected.
    """
    motion, data = {}, {}
    last = -np.inf
    for frame in frames:
        k, n, clock = frame['id'], frame['robot_id'], float(frame['arrival_s'])
        if k in data or not np.isfinite(clock) or clock < last:
            raise ValueError('Invalid frame ID or release order')
        last = clock
        T = valid_transform(frame['T_local_camera'])
        data[k] = dict(name=n, pose=T, clock=clock, rgb=frame['rgb'])
        # E21 routines call the pose list 'level'. Here all endpoints are
        # in camera axes, so preserve full raw camera deltas without leveling.
        track = motion.setdefault(n, dict(ids=[], level=[]))
        track['ids'].append(k)
        track['level'].append(T)
    rows = [(q, t, valid_transform(T)) for q, t, T in rows]
    proofs = _proofs(data, rows)
    edges = _factors(rows, proofs)
    groups = components(list(motion), edges, data)
    fitted = {}
    for names in groups:
        factors = [e for e in edges if data[e[0]]['name'] in names]
        initial = initialize(motion, factors, names)
        if factors:
            anchor = motion[names[0]]['ids'][0]
            initial = optimize(motion, factors, names, initial, anchor)
        # Isolated runs already have zero residual on every local edge.
        fitted.update({k: pose.tolist() for k, pose in initial.items()})
    return dict(proofs=proofs, poses=fitted, components=groups)
