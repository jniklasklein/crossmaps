"""E22: can an existing map tell us where to ask for fresh evidence?

An offline request policy, not a way of initializing the local fit. The E21
graph only affects ranking. New loops need two *new* E20 near-channel fits;
neither the prior nor an old closure can stand in for one of them.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import Trial
from collab_retrieval_exchange import _GlobalIndex
from full_data import file_hash, write
from full_fusion import CONFIG
from full_rescue import Bank
from full_rescue_score import verdict
from full_semantic import load_frames
from graph_blind20 import read_predictions, search, variants
from graph_cycle20 import links, scheduled_hits
from graph_rules19 import seed_arms
from graph_score19 import camera
from paired_metrics import grade
from paired_prepare import ORDER


LIMITS = (10, 40)
SEED = 20261216


def observations(job, trial):
    """Reconstruct E17 FP16 whole-image descriptor and E20 view-change inputs."""
    views, descriptors, features = {}, {}, {}
    for name in ORDER:
        index = descriptors[name] = _GlobalIndex()
        hashes = {}
        for f in load_frames(job/'data', name, job/'surveys'/name):
            key = f['id']
            index.add(f)
            hashes[key] = f['feature_hash']
            frame = dict(f, surfaces=[])
            trial._cache_features(frame)
            views[key] = dict(T_local_camera=f['T_local_camera'],
                              _view_thumbnail=frame['_view_thumbnail'])
        file = job/'data'/name/'features.json'
        if hashes != json.loads(file.read_bytes())['features']:
            raise ValueError('Different DINO bank')
        features[name] = file_hash(file)
    return views, descriptors, features


def schedules(groups, prior, dino, old, limits=LIMITS):
    """Same number of fresh unordered checks per drive pair. No fit input."""
    plans = defaultdict(dict)
    rng = np.random.default_rng(SEED)
    for a, b in combinations(groups, 2):
        sims = {(x, y): score for x in groups[a]
                for y, score in dino[a].rank(x, dino[b], 'global')}
        if len(sims) != len(groups[a])*len(groups[b]):
            raise ValueError('Incomplete similarity bank')
        pairs = [(x, y) for x in groups[a] for y in groups[b] if frozenset((x, y)) not in old]
        if len(pairs) < max(limits):
            raise ValueError('Insufficient unused pairs')
        distances = {(x, y): np.linalg.norm(prior[x][:3, 3]-prior[y][:3, 3]) for x, y in pairs}
        orders = dict(dino=sorted(pairs, key=lambda p: (-sims[p], p)),
                      pgo=sorted(pairs, key=lambda p: (distances[p], p)),
                      random=[pairs[i] for i in rng.permutation(len(pairs))])
        for name, order in orders.items():
            for n in limits:
                plans[f'{name}_{n}'][a, b] = order[:n]
        plans['exhaustive'][a, b] = pairs
    return dict(plans)


def exposures(bank, events, rows):
    """Drive-local frame indices of E21 proof centres and texture inliers.

    The E19 fallback has no complete frame lineage for its object tracks.
    Record its centres; don't assume that detects every correlation.
    """
    used = defaultdict(set)
    inliers = {frozenset(bank.keys[i]): (bank.keys[i], row[1]) for i, row in rows.items()}
    for _, channel, _, _, left, right, *_ in events:
        for pair in (left, right):
            for k in pair:
                c = bank.centres[k]
                used[c['name']].add(c['index'])
            if channel:
                keys, captures = inliers[frozenset(pair)]
                for k, ids in zip(keys, captures):
                    used[bank.centres[k]['name']].update(ids)
    return used


def confirm(plan, pool, views, trial, strict=False):
    """The E20 adaptive-near verifier, per unordered drive pair, in b→a direction."""
    events, fits, reuse = [], 0, 0
    for (a, b), requests in plan.items():
        poses, captures = {}, {}
        for x, y in requests:
            if (x, y) not in pool:
                continue
            pose, evidence, reused = pool[x, y]
            reuse += int(reused)
            if strict and reused:
                continue
            poses[y, x], captures[y, x] = pose, evidence
        fits += len(poses)
        order = list(poses)
        support = links(poses, captures, views, trial)['local', 'disjoint']
        for l, r in scheduled_hits(order, support):
            events.append((order.index(r), 1, order.index(l), (b, a), l, r, poses[l], poses[r]))
    return events, fits, reuse


def texture_pool(bank, rows, used):
    pool = {}
    for i, (T, captures, *_) in rows.items():
        if np.linalg.norm(T[:2, 3]) > 10.:
            continue
        a, b = bank.keys[i]
        reused = any(not ids.isdisjoint(used[c['name']]) or c['index'] in used[c['name']]
                     for c, ids in zip((bank.centres[a], bank.centres[b]), captures))
        pool[a, b] = camera(bank, i, T, b), captures, reused
    return pool


def held_out(eligible, old, plans):
    """A common test set for all budgeted arms. Never score exhaustive on it."""
    blocked = old.union(frozenset(p) for key, plan in plans.items() if key != 'exhaustive'
                        for requests in plan.values() for p in requests)
    return [(x, y) for x, y in eligible if frozenset((x, y)) not in blocked]


def relative(known, pairs, graph):
    errors = [grade(np.linalg.inv(known[a]) @ known[b], np.linalg.inv(graph[a]) @ graph[b])
              for a, b in pairs]
    if not errors:
        return dict(n=0, correct=0, rmse_m=None, rmse_deg=None)
    return dict(n=len(errors), correct=sum(x['ok'] for x in errors),
                **{f'rmse_{key}': round(float(np.sqrt(np.mean([x[key]**2 for x in errors]))), 6)
                   for key in ('m', 'deg')})


def counts(items):
    return {k: items.count(k) for k in ('correct', 'wrong', 'unknown')}


def score_new(known, extra, events, old_lanes):
    by_edge = {(a, b): grade(np.linalg.inv(known[a]) @ known[b], T)['ok']
               if a in known and b in known else None for a, b, T, _ in extra}
    pairs = defaultdict(list)
    for _, _, _, (b, a), l, r, *_ in events:
        pairs[a, b].append(verdict([by_edge[l[::-1]], by_edge[r[::-1]]]))
    proofs = [v for vals in pairs.values() for v in vals]
    return dict(edges=counts([verdict([v]) for v in by_edge.values()]),
                proofs=counts(proofs), drive_pairs=len(pairs),
                first_per_pair=counts([vals[0] for vals in pairs.values()]),
                added_drive_pairs={f'{a}+{b}': vals[0] for (a, b), vals in pairs.items()
                                   if frozenset((a, b)) not in old_lanes})


def evaluate(job, flags, folder, structure, neighbours, work, labels, baseline, planner=None):
    import graph_trajectory21 as graph
    from kimera_score import reference
    from paired_cohort import make

    cv2.setNumThreads(1)
    expected = json.loads(baseline.read_bytes())
    bank = Bank(job)
    paths = [structure, neighbours, folder/'flat.npz', work/'near.npz', work/'corners.npz',
             *[flags/(f+'.npz') for f in ('views', 'parts', 'texture')]]
    if {**bank.hashes, **{p.name: file_hash(p) for p in paths}} != expected['inputs']:
        raise ValueError('Different E21 inputs')
    e18 = seed_arms(bank, flags, structure, neighbours)['e18']
    rows = variants(read_predictions(work/'near.npz', bank, 15, work/'corners.npz'))['adaptive']
    decisions = search(job, bank, folder, e18, {'near_adaptive': rows})
    original = graph.accepted(bank, decisions)
    edges, stats = graph.constraints(bank.centres, original, ORDER)
    if any(v != expected['results']['all'][k] for k, v in stats.items()):
        raise ValueError('Different E21 proof stream')
    motion = {n: graph.read_motion(job, n, bank.runs[n]) for n in ORDER}
    init = graph.initialize(motion, edges, ORDER)
    anchor = motion[ORDER[0]]['ids'][0]
    prior = graph.optimize(motion, edges, ORDER, init, anchor)
    old = {frozenset(p) for r in bank.blind['links'] for p in r['order']['global']}
    old_lanes = {frozenset(e[3]) for e in original}
    trial = Trial(CONFIG, 'global', {})
    views, descriptors, features = observations(job, trial)
    if planner is None:
        plans = schedules({n: motion[n]['ids'] for n in ORDER}, prior, descriptors, old)
    else:
        plans = planner(motion, edges, prior, descriptors, old)
    pool = texture_pool(bank, rows, exposures(bank, original, rows))
    frozen = {'e21': ({}, [], [], prior)}
    for key, plan in plans.items():
        requested = [p for requests in plan.values() for p in requests]
        pairs = {frozenset(p) for p in requested}
        if pairs & old or len(pairs) != len(requested):
            raise ValueError('Repeat check')
        for strict in (False, True):
            events, fits, reused = confirm(plan, pool, views, trial, strict)
            extra, _ = graph.constraints(bank.centres, events, ORDER)
            if any(frozenset((x, y)) not in pairs or (strict and pool[x, y][2])
                   for x, y, *_ in extra):
                raise ValueError('Closure outside permitted checks')
            info = dict(checks=len(requested), order_hash=sha256(json.dumps(requested).encode()).hexdigest(),
                        usable_fits=fits, candidate_fits_reusing_exposures=reused,
                        edges_reusing_exposures=sum(pool[x, y][2] for x, y, *_ in extra))
            # Hold initialization, gauge, factors and stopping criteria fixed.
            fitted = graph.optimize(motion, edges+extra, ORDER, init, anchor) if extra else prior
            frozen[key+('_fresh' if strict else '')] = (info, events, extra, fitted)

    # Labels and the supplied-pair list first enter here, *after* freezing all graphs.
    cohort, known = make(job/'data', labels, ORDER)
    for name, run in cohort['runs'].items():
        if run['labels'] != expected['runs'][name]['labels']:
            raise ValueError('Different E21 reference')
    eligible = [r['keys'] for r in cohort['selected']]
    tests = held_out(eligible, old, plans)
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    matched = {mode: {n: graph.associations(run, refs[n], mode) for n, run in motion.items()}
               for mode in ('sparse', 'dense')}
    results = {}
    for key, (info, events, extra, fitted) in frozen.items():
        xyz = {n: graph.dense_xyz(motion[n], fitted) for n in ORDER}
        ate = {mode: graph.ate(xyz, targets) for mode, targets in matched.items()}
        if key == 'e21' and any(v != expected['results']['all'][m]['pgo'] for m, v in ate.items()):
            raise ValueError('Different E21 trajectory')
        results[key] = dict(**info, **score_new(known, extra, events, old_lanes), ate=ate,
                            held_out=None if key.startswith('exhaustive') else relative(known, tests, fitted),
                            all_overlaps=relative(known, eligible, fitted))
    return dict(e21=file_hash(baseline), features=features, seed=SEED, limits=list(LIMITS),
                e21_unique_requests=len(old), held_out_hash=sha256(json.dumps(tests).encode()).hexdigest(),
                results=results)


def main(planner=None, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'baseline'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args, planner=planner)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different E22 retroactive result')
        print('Reproduced E22 retroactive results.')
    else:
        write(out, result)
        print('Scored E22 retroactive results.')


if __name__ == '__main__':
    main()
