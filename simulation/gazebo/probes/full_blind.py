"""E17 blind semantic replay. No pose labels, eligibility or GT time joins.

Search all five other routes; retain ranks before scoring. Separately replay
the native first-confirmation backend for each ordered pair of drives, using
two requests per query per peer, not the top 2 from the whole fleet.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from annex_negative import CONFIG
from annex_score import geometry, VERIFY, worker_settings
from benchmark_alignment_peer import first_promotions
from collab_context_history import MajorityHistory
from collab_dual_shortlist import DualShortlist
from collab_object_retrieval import MODES, ObjectIndex
from collab_retrieval_exchange import _GlobalIndex
from full_data import file_hash, write
from full_semantic import load_frames
from paired_prepare import ORDER
from paired_objects import read_run

RANKERS = ('global', *MODES, 'dual')
LANES = ('global', 'dual')


def frames(root, surveys, pilot):
    views = {}
    for name in ORDER:
        report = json.loads((root/name/'features.json').read_bytes())
        if file_hash(root/name/'landmarks.json') != report['maps']:
            raise ValueError('Different object bank')
        rows = list(load_frames(root, name, surveys if pilot else surveys/name))
        if {f['id']:f['feature_hash'] for f in rows} != report['features']:
            raise ValueError('Different local feature extraction')
        views[name] = rows
    if len({f['feature_space_id'] for bank in views.values() for f in bank}) != 1:
        raise ValueError('Mixed descriptor spaces')
    return views


def indices(views):
    groups, sizes = {}, {}
    for name, rows in views.items():
        g, o, d = _GlobalIndex(), ObjectIndex(), DualShortlist()
        sizes[name] = dict(global_bytes=0, object_bytes=0)
        for f in rows:
            g.add(f)
            o.add(f)
            a, b = g.encode(f['id']), o.encode(f['id'])
            sizes[name]['global_bytes'] += 4 + len(a)
            sizes[name]['object_bytes'] += 4 + len(b)
            d.add_encoded(a, b)
        groups[name] = (g, o, d)
    return groups, sizes


def rankings(views):
    groups, sizes = indices(views)
    jobs = {(a,b):{m:[] for m in LANES} for a,b in permutations(views, 2)}
    hits = {}
    for name, rows in views.items():
        g, o, d = groups[name]
        for f in rows:
            key = f['id']
            out = {m:[] for m in RANKERS}
            for peer, (other_g, other_o, other_d) in groups.items():
                if name == peer:
                    continue
                choices = dict(global_=g.rank(key, other_g, 'global'),
                               dual=d.rank(key, other_d, limit=16))
                choices['global'] = choices.pop('global_')
                choices.update({m:o.rank(key, other_o, m) for m in MODES})
                for mode, ranking in choices.items():
                    out[mode].extend(ranking[:10])
                    if mode in LANES:
                        jobs[name,peer][mode].extend((key,k) for k,_ in ranking[:2])
            hits[key] = {m:[k for k,_ in sorted(rows, key=lambda x:(-x[1],x[0]))[:10]]
                         for m,rows in out.items()}
        print('Ranked', name, len(rows), flush=True)
    return hits, sizes, jobs


def assess(source, target, jobs, pool):
    # Both archives available offline. In promotion order the full peer bank
    # precedes local queries; extra local views may not look into the future.
    ordered = target + source
    data = {v['id']:v for v in ordered}
    history = MajorityHistory(ordered)
    checks = sorted(set(jobs['global'] + jobs['dual']))

    def verify(pair):
        a,b = (data[key] for key in pair)
        return geometry.verify_rgbd(a, b, **VERIFY)

    grid = dict(zip(checks, pool.map(verify, checks)))
    guarded = {}
    accepted = []
    for (q,t), fit in grid.items():
        if fit['ok']:
            T = fit['T_target_source']
            decision = history.assess(q, t, T)
            accepted.append(dict(keys=[q,t], camera=T, veto=bool(decision['veto']),
                                 extra=int(decision['extra'])))
            if decision['veto']:
                fit = dict(fit, ok=False, reason='withheld')
        guarded[q,t] = fit
    events = {}
    for mode, pairs in jobs.items():
        arm = dict(checks=[dict(source=q,target=t,time_s=i) for i,(q,t) in enumerate(pairs,1)])
        for label, cache in [('raw',grid), ('context',guarded)]:
            first = first_promotions(arm, ordered, CONFIG, cache).get(source[0]['robot_id'])
            events[mode+'_'+label] = first
    return dict(order=jobs, unique=len(grid), verified=accepted, events=events)


def run(root, surveys, out, workers, pilot):
    views = frames(root, surveys, pilot)
    hits, sizes, jobs = rankings(views)
    links = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (a,b), order in jobs.items():
            with worker_settings(len(views[a])+len(views[b])):
                row = assess(views[a], views[b], order, pool)
            links.append(dict(query=a, peer=b, **row))
            print(a, b, row['unique'], 'checks', len(row['verified']), 'fits', flush=True)
    write(out, dict(inputs={name:read_run(root, name)['sha256'] for name in ORDER},
                    hits=hits, sizes=sizes, links=links))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('surveys', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--workers', type=int, default=5)
    cli.add_argument('--pilot', action='store_true')
    run(**vars(cli.parse_args()))
