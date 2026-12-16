"""E22. Sparsify already-confirmed E20 cross factors; no new requests.

Caps pay for *back-end factors*, not images, feature tables or the front end.
Drive-wise odometry, initialization and optimizer are all E21's. Selection
has no references and is finished before opening the first scoring file.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
from evo.core import geometry
import numpy as np
from scipy.linalg import solve

from full_data import file_hash, write
from full_rescue import Bank
from graph_blind20 import read_predictions, search, variants
from graph_proposal19 import local_graphs
from graph_reverse20 import propose, submaps
from graph_rules19 import models, seed_arms, transform
from graph_trajectory21 import (accepted, associations, ate, constraints, dense_xyz,
                                initialize, optimize, read_motion)
from kimera_score import reference
from mv_roman_graph import decode, proposal
from paired_metrics import gravity
from paired_prepare import ORDER
from scene_witness import _load


CONTROL = (Path(__file__).resolve().parents[1] / 'baselines' /
           'object-guided-kimera-tables-20261216/trajectory.json')
CAPS = (15, 30, 60)
POLICIES = ('support', 'spread', 'independence', 'graph', 'graph_independence')


def layout_tracks(a, b, tracks, expected):
    """Recover the exact upright witnesses, not every nearby track."""
    winner = proposal(b['objects'], a['objects'])['best']
    if not (np.allclose(winner['R'], expected[:2, :2], atol=1e-8, rtol=0)
            and np.allclose(winner['t'], expected[:2, 3], atol=1e-8, rtol=0)):
        raise ValueError('Different layout solution')
    groups = []
    for c, ids in zip((b, a), zip(*winner['pairs'])):
        L = gravity(c['body'])
        archive = tracks[c['name']]
        xy = np.stack([r['xy'] for r in archive])
        group = set()
        for i in ids:
            obj = c['objects'][i]
            world = L[:2, :2] @ obj['xy'] + L[:2, 3]
            candidates = np.flatnonzero(np.linalg.norm(xy-world, axis=1) < 1e-7)
            k, = [int(j) for j in candidates if all(archive[j][s] == obj[s]
                                                    for s in ('width', 'height'))]
            group.add(k)
        groups.append(group)
    return groups[::-1]


def texture_support(bank, job, anchors, corners, needed):
    """Replay only the selected E20 proposals to recover descriptor row IDs."""
    raw = _load(job, anchors)
    vertices = dict(zip(bank.centres, local_graphs(bank, job, 15)[0]))
    maps = {key: (ids, L) for n, run in bank.runs.items()
            for key, ids, L in submaps(run, raw[n+'_xyz'], raw[n+'_index'], vertices, 15)}
    result = {}
    with np.load(corners, allow_pickle=False) as data:
        if data['anchors'].item() != file_hash(anchors):
            raise ValueError('Different feature archive')
        for u, v in combinations(ORDER, 2):
            links = data[u+'-'+v]
            left, right = links[:, :2].astype(int).T
            for i, (T, frames, count, *_) in needed.items():
                a, b = bank.keys[i]
                if (bank.centres[a]['name'], bank.centres[b]['name']) != (u, v):
                    continue
                ix, L = maps[a]
                iy, R = maps[b]
                pairs = np.flatnonzero(np.isin(left, ix) & np.isin(right, iy))
                x, y = left[pairs], right[pairs]
                p = (raw[u+'_xyz'][x]-L[:3, 3]) @ L[:3, :3]
                q = (raw[v+'_xyz'][y]-R[:3, 3]) @ R[:3, :3]
                j, k = raw[u+'_index'][x], raw[v+'_index'][y]
                fit, keep, _ = propose(p, q, j, k, links[pairs, 2])
                if (not np.allclose(fit, T, atol=1e-8, rtol=0) or count != len(keep)
                        or (set(j[keep]), set(k[keep])) != frames):
                    raise ValueError('Different texture solution or captures')
                result[i] = (set(x[keep]), set(y[keep]))
    return result


def provenance(edges, job, bank, e18, folder, anchors, corners, near):
    """Namespace IDs by drive and measurement family, but share frame IDs."""
    lookup = {pair: i for i, pair in enumerate(bank.keys)}
    index = {k: i for i, k in enumerate(bank.centres)}
    tracks = {n: decode((job/'data'/n/'tracks.bin').read_bytes())['objects'] for n in ORDER}
    visual = {tuple(v['keys']) for row in bank.blind['links'] for v in row['verified']}
    rows, nodes = models(folder, bank, 'flat')
    ids = [lookup.get((t, q), lookup.get((q, t))) for t, q, _, _ in edges]
    descriptors = texture_support(bank, job, anchors, corners,
                                  {i: near[i] for i, edge in zip(ids, edges) if edge[3]})
    families, groups = [], []
    for (t, q, Z, channel), i in zip(edges, ids):
        a, b = bank.keys[i]
        ca, cb = bank.centres[a], bank.centres[b]
        if channel:
            family, units = 'texture', descriptors[i]
            expected, captures = near[i][:2]
        elif (q, t) in visual:
            # E17 archived only the two centre IDs, not individual RGB-D inliers.
            family, units, expected = 'visual', (set(), set()), None
            captures = ({ca['index']}, {cb['index']})
        else:
            if i in e18:
                expected = e18[i]
                family, units = 'layout', layout_tracks(ca, cb, tracks, expected)
            else:
                expected = transform(rows[i])
                corr = rows[i][11:].astype(int)
                x = np.flatnonzero(corr >= 0)
                units = (set(nodes[index[a], x]), set(nodes[index[b], corr[x]]))
                family = 'margin'
            captures = [{f for k in group for f in tracks[c['name']][k]['ids']}
                        for c, group in zip((ca, cb), units)]
        if expected is not None and not np.allclose(
                Z, expected if t == a else np.linalg.inv(expected), atol=1e-7, rtol=0):
            raise ValueError('Wrong witness direction or channel')
        families.append(family)
        kind = 'feature' if channel else 'track'
        tokens = []
        for c, group, frames in zip((ca, cb), units, captures):
            if not frames or (family != 'visual' and (not group or min(group) < 0)):
                raise ValueError('Missing provenance')
            for tag, values in ((kind, group), ('capture', frames)):
                if values:
                    tokens.append(tuple((c['name'], tag, int(k)) for k in sorted(values)))
        groups.append(tokens)
    return families, groups


def supports(edges, events):
    """Count distinct confirming centre pairs, not duplicated reverse requests."""
    peers = defaultdict(set)
    for _, channel, _, _, left, right, *_ in events:
        a, b = frozenset(left), frozenset(right)
        peers[a, channel].add(b)
        peers[b, channel].add(a)
    return [len(peers[frozenset((i, j)), lane]) for i, j, _, lane in edges]


def seed_tree(owners, edges, names):
    """Same first connecting edges as E21 initialize(); never drop a drive."""
    tree, attached = [], {names[0]}
    while len(attached) < len(names):
        for i, (u, v, *_) in enumerate(edges):
            if (owners[u] in attached) != (owners[v] in attached):
                tree.append(i)
                attached.update((owners[u], owners[v]))
                break
        else:
            raise ValueError('Disconnected confirmation graph')
    return tree


def kernel(motion, edges, tree):
    """B^T L^-1 B on the grounded graph. Scalar translation proxy, not SE(3)."""
    ids = [k for run in motion.values() for k in run['ids']]
    idx = {k: i for i, k in enumerate(ids)}
    laplacian = np.zeros((len(ids), len(ids)))
    for run in motion.values():
        for u, v in zip(run['ids'], run['ids'][1:]):
            i, j = idx[u], idx[v]
            laplacian[i, i] += 100.
            laplacian[j, j] += 100.
            laplacian[i, j] -= 100.
            laplacian[j, i] -= 100.
    B = np.zeros((len(ids)-1, len(edges)))
    for k, (u, v, *_) in enumerate(edges):
        for key, sign in ((u, 1.), (v, -1.)):
            if idx[key]:
                B[idx[key]-1, k] = sign
    L = laplacian[1:, 1:] + B[:, tree] @ B[:, tree].T
    return B.T @ solve(L, B, assume_a='pos')


def update(K, i):
    return K - np.outer(K[:, i], K[i]) / (1 + K[i, i])


def discount(tokens, used):
    # Equal weight per side and family. Reusing the same capture via a
    # different descriptor is partial reuse, not another independent sensor.
    return sum(sum(1./(1+used[t]) for t in group)/len(group)
               for group in tokens)/len(tokens)


def rank(policy, edges, tree, tokens, strength, K, centres, limit):
    chosen, used = list(tree), Counter()
    poses = {u: c['body'][:3, 3] for u, c in centres.items()}
    distance = {u: np.inf for u in poses}

    def add(i):
        used.update(t for group in tokens[i] for t in group)
        if policy == 'spread':
            for u in edges[i][:2]:
                for v in distance:
                    if centres[u]['name'] == centres[v]['name']:
                        distance[v] = min(distance[v], np.linalg.norm(poses[v]-poses[u]))

    for k in tree:
        add(k)
    while len(chosen) < limit:
        def score(i):
            if policy == 'support':
                return strength[i]
            if policy == 'spread':
                return sum(distance[k] for k in edges[i][:2])
            if policy == 'graph':
                return K[i, i]
            if policy == 'independence':
                return discount(tokens[i], used)
            if policy == 'graph_independence':
                return K[i, i] * discount(tokens[i], used)
            raise ValueError('Unknown policy')
        # Deterministic original order at ties. Never consume a duplicate slot.
        remaining = (i for i in range(len(edges)) if i not in chosen)
        i = max(remaining, key=lambda x: round(score(x), 10))
        chosen.append(i)
        add(i)
        if policy.startswith('graph'):
            K = update(K, i)
    return chosen


def audit(order, edges, families, tokens, owners):
    multiplicity = Counter(t for i in order for group in tokens[i] for t in group)
    pairs = {tuple(sorted(owners[v] for v in edges[i][:2])) for i in order}
    return dict(edges=len(order), drive_pairs=len(pairs),
                families=dict(Counter(families[i] for i in order)),
                unique=dict(Counter(t[1] for t in multiplicity)),
                uses=dict(Counter(t[1] for t in multiplicity.elements())),
                withheld_pairs=sorted('+'.join(p) for p in set(
                    combinations(sorted(set(owners.values())), 2))-pairs))


def predict(job, flags, folder, structure, neighbours, work, anchors):
    cv2.setNumThreads(1)
    bank = Bank(job)
    e18 = seed_arms(bank, flags, structure, neighbours)['e18']
    rows = read_predictions(work/'near.npz', bank, 15, work/'corners.npz')
    near = variants(rows)['adaptive']
    decisions = search(job, bank, folder, e18, {'near_adaptive': near})
    events = accepted(bank, decisions)
    edges, counts = constraints(bank.centres, events, ORDER)
    if counts != dict(proofs=290, lanes=21, drive_pairs=11, loop_edges=135, local_edges=58):
        raise ValueError('Different blind confirmations: '+str(counts))
    motion = {n: read_motion(job, n, bank.runs[n]) for n in ORDER}
    owners = {k: c['name'] for k, c in bank.centres.items()}
    tree = seed_tree(owners, edges, ORDER)
    K = kernel(motion, edges, tree)
    families, tokens = provenance(edges, job, bank, e18, folder, anchors,
                                  work/'corners.npz', near)
    strength = supports(edges, events)
    orders = {p: rank(p, edges, tree, tokens, strength, K, bank.centres, max(CAPS))
              for p in POLICIES}
    selections = {'seed_only': tree, 'full': list(range(len(edges)))}
    for size in CAPS:
        for policy, order in orders.items():
            selections[f'{policy}_{size}'] = order[:size]

    # Diagnostic only: a literal no-reuse rule after the common seed.
    hard = list(tree)
    seen = {t for i in tree for group in tokens[i] for t in group}
    for i, groups in enumerate(tokens):
        ids = {t for group in groups for t in group}
        if seen.isdisjoint(ids):
            hard.append(i)
            seen.update(ids)
    initial = initialize(motion, edges, ORDER)
    solved, results = {}, {}
    for key, chosen in selections.items():
        loops = [edges[i] for i in sorted(chosen)]
        init = initialize(motion, loops, ORDER)
        if init is None or any(not np.array_equal(init[k], initial[k]) for k in initial):
            raise ValueError('Initialization changed')
        values = optimize(motion, loops, ORDER, init, motion[ORDER[0]]['ids'][0])
        solved[key] = {n: dense_xyz(motion[n], values) for n in ORDER}
        results[key] = audit(chosen, edges, families, tokens, owners)
    paths = [structure, neighbours, folder/'flat.npz', work/'near.npz', work/'corners.npz',
             *[flags/(f+'.npz') for f in ('views', 'parts', 'texture')]]
    return motion, solved, dict(
        inputs={**bank.hashes, **{p.name: file_hash(p) for p in paths}},
        anchors=file_hash(anchors), motion={n: bank.runs[n]['motion_hash'] for n in ORDER},
        control=counts, odometry=sum(len(m['ids'])-1 for m in motion.values()),
        seed=tree, orders=orders, results=results,
        strict_in_order=audit(hard, edges, families, tokens, owners))


def decompose(values, matched):
    """Split E21's pooled residuals by drive; never refit individual drives."""
    pairs = [(est[matched[n][0]], matched[n][1]) for n, est in values.items()]
    X, Y = (np.vstack(v) for v in zip(*pairs))
    R, p, _ = geometry.umeyama_alignment(X.T, Y.T, with_scale=False)
    return {n: round(float(np.sqrt(np.mean(np.sum((x @ R.T + p - y)**2, axis=1)))), 6)
            for n, (x, y) in zip(values, pairs)}


def evaluate(labels, **kwargs):
    motion, solved, record = predict(**kwargs)
    # First reference access. Keep the E21 associations and joint fit.
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    record['labels'] = {n: file_hash(labels/(n+'.csv')) for n in ORDER}
    control = json.loads(CONTROL.read_bytes())
    if (record['inputs'] != control['inputs'] or any(
            control['runs'][n][kind] != record[kind][n]
            for n in ORDER for kind in ('labels', 'motion'))):
        raise ValueError('Different inputs from E21')
    for mode in ('sparse', 'dense', 'padded'):
        matched = {n: associations(run, refs[n], mode) for n, run in motion.items()}
        for key, values in solved.items():
            record['results'][key][mode] = ate(values, matched)
            if mode == 'sparse':
                record['results'][key]['sparse_by_drive_m'] = decompose(values, matched)
        if record['results']['full'][mode] != control['results']['all'][mode]['pgo']:
            raise ValueError('E21 full control did not reproduce')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'anchors'):
        parser.add_argument(key, type=Path)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(parser.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Changed selection result')
    else:
        write(out, result)
    for name, row in result['results'].items():
        print(name, row['drive_pairs'], row['sparse']['rms_m'], row['dense']['rms_m'])
