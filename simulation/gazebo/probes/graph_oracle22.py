"""E22 evaluator-only counterfactuals. No label-derived outputs for the matcher."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from evo.core import geometry

from full_data import file_hash, write
from graph_trajectory21 import (Bank, ORDER, PAIR, accepted, associations, ate, constraints,
                                dense_xyz, initialize, optimize, read_motion, read_predictions,
                                reference, search, seed_arms, variants)
from paired_metrics import eligible, gravity, grade


def oracle(edges, known):
    """Preserve endpoints and orientation. A missing label never removes a factor."""
    return [(i, j, np.linalg.inv(known[i]) @ known[j] if i in known and j in known else Z, ch)
            for i, j, Z, ch in edges]


def along(motion, names):
    owners, arcs = {}, {}
    for n in names:
        run = motion[n]
        s = np.r_[0., np.linalg.norm(np.diff(run['xyz'], axis=0), axis=1).cumsum()]
        for k, x in zip(run['ids'], s[run['indices']]):
            owners[k], arcs[k] = n, float(x)
    return owners, arcs


def pair(e, owners):
    return tuple(sorted((owners[e[0]], owners[e[1]])))


def spread(pool, owners, arcs, count, initial=(), quotas=None, seed=None):
    """Greedily minimize summed path distance of all nodes to their nearest endpoint.

    Uncovered drives initially pay their full length at each node. A random
    control has the identical eligible pool and any quotas, not the same order.
    """
    if count < 0 or count > len(pool):
        raise ValueError('Impossible budget')
    left = None if quotas is None else Counter(quotas)
    if left is not None and (sum(left.values()) != count or left - Counter(pair(e, owners) for e in pool)):
        raise ValueError('Cannot preserve drive-pair multiplicities')
    keys = list(arcs)
    who = np.array([owners[k] for k in keys])
    s = np.array([arcs[k] for k in keys])
    dist = np.where(who[:, None] == who, abs(s[:, None] - s), np.inf)
    gap = np.array([max(s[who == n]) for n in who])
    idx = {k: i for i, k in enumerate(keys)}
    for a, b, *_ in initial:
        gap = np.minimum(gap, np.minimum(dist[idx[a]], dist[idx[b]]))
    rng = np.random.default_rng(seed)
    remaining = list(range(len(pool)))
    chosen = []
    for _ in range(count):
        options = [j for j in remaining if left is None or left[pair(pool[j], owners)]]
        if seed is None:
            benefits = np.maximum(0., gap - dist).sum(axis=1)
            j = max(options, key=lambda x: sum(benefits[idx[k]] for k in pool[x][:2]))
        else:
            j = int(rng.choice(options))
        a, b = pool[j][:2]
        gap = np.minimum(gap, np.minimum(dist[idx[a]], dist[idx[b]]))
        if left is not None:
            left[pair(pool[j], owners)] -= 1
        chosen.append(pool[j])
        remaining.remove(j)
    return chosen


def rms(values):
    return round(float(np.sqrt(np.mean(np.square(values)))), 6)


def evaluate_arm(motion, names, edges, init, targets, owners, arcs):
    poses = optimize(motion, edges, names, init, motion[names[0]]['ids'][0])
    pred = {n: dense_xyz(motion[n], poses) for n in names}
    scores = {mode: ate(pred, y) for mode, y in targets.items()}
    active = {k for e in edges for k in e[:2]}
    gap = {k: min(abs(arcs[k] - arcs[j]) for j in active if owners[k] == owners[j])
           for k in arcs}
    matched = targets['sparse']
    X = np.vstack([pred[n][matched[n][0]] for n in names])
    Y = np.vstack([matched[n][1] for n in names])
    R, p, _ = geometry.umeyama_alignment(X.T, Y.T, with_scale=False)
    delta = X @ R.T + p - Y
    ids = {n: dict(zip(motion[n]['indices'], motion[n]['ids'])) for n in names}
    keys = [ids[n][i] for n in names for i in matched[n][0]]
    d = np.array([gap[k] for k in keys])
    err = np.linalg.norm(delta, axis=1)
    def group(mask):
        return dict(n=int(mask.sum()), rms_m=rms(err[mask]) if mask.any() else None)
    if rms(err) != scores['sparse']['rms_m']:
        raise ValueError('Pooled scoring mismatch')
    return dict(**scores, loops=len(edges), endpoints=len(active),
                drive_pairs=len(set(pair(e, owners) for e in edges)),
                horizontal_m=rms(np.linalg.norm(delta[:, :2], axis=1)), vertical_m=rms(delta[:, 2]),
                mean_gap_m=round(float(d.mean()), 6), p90_gap_m=round(float(np.percentile(d, 90)), 6),
                at_loop=group(d == 0), within_50m=group((d > 0) & (d <= 50)),
                beyond_50m=group(d > 50),
                runs={n: group(np.array([owners[k] == n for k in keys])) for n in names})


def diagnose(motion, centres, names, measured, init, refs, known, possible, previous):
    owners, arcs = along(motion, names)
    targets = {mode: {n: associations(motion[n], refs[n], mode) for n in names}
               for mode in ('sparse', 'dense')}
    def score(edges):
        return evaluate_arm(motion, names, edges, init, targets, owners, arcs)
    base = score(measured)
    if any(base[m] != previous[m]['pgo'] for m in targets):
        raise ValueError('Different E21 solution')
    exact = oracle(measured, known)
    same = score(exact)
    costs = [grade(Z, e[2]) for e, (a, b, Z, _) in zip(measured, exact)
             if a in known and b in known]
    quotas = Counter(pair(e, owners) for e in measured)
    seen = {frozenset(e[:2]) for e in measured}
    valid = [e for e in possible if e[0] in owners and e[1] in owners]
    extras = [e for e in valid if frozenset(e[:2]) not in seen]
    # The original locations stay feasible even outside the footprint rule.
    universe = [e for e in exact if e[0] in known and e[1] in known] + extras
    fixed = [e for e in measured if e[0] not in known or e[1] not in known]
    quotas.subtract(pair(e, owners) for e in fixed)
    def relocate(seed):
        return fixed + spread(universe, owners, arcs, len(exact)-len(fixed),
                              initial=fixed, quotas=quotas, seed=seed)
    relocated = score(relocate(None))
    random = [score(relocate(seed)) for seed in range(10)]
    additions = spread(extras, owners, arcs, min(60, len(extras)), initial=exact)
    added = {str(b): score(exact + additions[:b]) for b in (30, 60) if b <= len(extras)}
    return dict(measured=base, replaced=len(costs), missing_labels=len(fixed),
                eligible=len(valid), original_outside=len(seen)+len(extras)-len(valid),
                translation_rms_m=rms([e['m'] for e in costs]),
                rotation_rms_deg=rms([e['deg'] for e in costs]),
                pass_1m_5deg=sum(int(e['ok']) for e in costs), same_locations=same,
                relocated=relocated, random={m: [r[m]['rms_m'] for r in random] for m in targets},
                added=added, complete=score(exact + extras))


def evaluate(job, flags, folder, structure, neighbours, work, labels, baseline):
    cv2.setNumThreads(1)
    prior = json.loads(baseline.read_bytes())
    bank = Bank(job)
    paths = [structure, neighbours, folder/'flat.npz', work/'near.npz', work/'corners.npz',
             *[flags/(f+'.npz') for f in ('views', 'parts', 'texture')]]
    if prior['inputs'] != {**bank.hashes, **{p.name: file_hash(p) for p in paths}}:
        raise ValueError('Different prediction cache')
    seed = seed_arms(bank, flags, structure, neighbours)['e18']
    rows = read_predictions(work/'near.npz', bank, 15, work/'corners.npz')
    decisions = search(job, bank, folder, seed, {'near_adaptive': variants(rows)['adaptive']})
    events = accepted(bank, decisions)
    motion = {n: read_motion(job, n, bank.runs[n]) for n in ORDER}
    frozen = {}
    for key, names in [('all', ORDER), ('outdoor_1_2_inferred', PAIR)]:
        loops, stats = constraints(bank.centres, events, names)
        if any(prior['results'][key][k] != v for k, v in stats.items()):
            raise ValueError('Changed proof set')
        frozen[key] = names, loops, initialize(motion, loops, names)

    # Reference-only branch begins here. Never export pair keys or transforms.
    for n in ORDER:
        if (file_hash(labels/(n+'.csv')) != prior['runs'][n]['labels'] or
                bank.runs[n]['motion_hash'] != prior['runs'][n]['motion']):
            raise ValueError('Changed motion or reference')
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    known = {}
    for k, c in bank.centres.items():
        pose = refs[c['name']].at(c['t'])
        if pose is not None:
            known[k] = gravity(pose)
    inv = {k: np.linalg.inv(T) for k, T in known.items()}
    possible = []
    for a, b in bank.keys:
        if a in known and b in known:
            T = inv[a] @ known[b]
            if eligible(T, bank.centres[a]['K'], bank.centres[b]['K']):
                possible.append((a, b, T, -1))
    if (len(known), len(possible), len(frozen['all'][1])) != (595, 522, 135):
        raise ValueError('Different E17/E21 cohort')
    return dict(baseline_sha256=file_hash(baseline), results={
        key: diagnose(motion, bank.centres, *args, refs, known, possible, prior['results'][key])
        for key, args in frozen.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'baseline'):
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
        print('Reproduced E22 oracle results.')
    else:
        write(out, result)
        print('Scored E22 oracle results.')
