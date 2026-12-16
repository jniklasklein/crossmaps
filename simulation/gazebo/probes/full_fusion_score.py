"""Evaluate the sealed fallback and scene test; truth is only read here."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from itertools import permutations

import numpy as np

from full_data import file_hash, write
from full_score import Evaluation, stats
from full_fusion import accepted
from paired_objects import read_run
from paired_prepare import ORDER


def tally(ev, lane, mode, stage):
    """Count first eligible hit per query, and wrong poses including far pairs."""
    queries = set()
    eligible = set()
    recovered = set()
    checked = list(map(tuple,lane['order'][mode]))
    rows = {tuple(r['keys']):r for r in lane['fits']}
    fits = {}
    counts = Counter()
    for q,t in checked:
        queries.add(q)
        if t in ev.targets.get(q,()):
            eligible.add(q)
        row = rows.get((q,t))
        if row is None or (stage == 'visual' and row['source'] != 'visual'):
            continue
        if stage == 'context' and row['veto']:
            counts['veto'] += 1
            continue
        if q not in ev.known or t not in ev.known:
            fits[q,t] = None
            counts['unknown'] += 1
            continue
        pose = row['refined' if stage in ('context','refined') else 'seed']
        ok = ev.judge(t,q,pose,camera=True)['ok']
        fits[q,t] = ok
        counts['correct' if ok else 'wrong'] += 1
        if ok and t in ev.targets.get(q,()):
            recovered.add(q)
    support = lane['support'][mode][stage]
    key = 'none'
    if support:
        pairs = list(map(tuple,support['pairs']))
        if (len(set(pairs))!=2 or not 1<=support['step']<=len(checked)
                or any(k not in checked[:support['step']] or k not in fits for k in pairs)):
            raise ValueError('Invalid corroboration or future support')
        values = [fits[p] for p in pairs]
        key = 'wrong' if False in values else 'unknown' if None in values else 'correct'
    counts['first_'+key] += 1
    counts.update(requests=len(checked), queries=len(queries), eligible=len(eligible),
                  recovered=len(recovered))
    return counts


def evaluate(job, labels, out):
    folder, root = job/'results', job/'data'
    path = folder/'combined.json'
    data = json.loads(path.read_bytes())
    for name in ('blind.json','layout.npz'):
        if data['hashes'][name] != file_hash(folder/name):
            raise ValueError('Different ranking or proposal bank')
    ev = Evaluation(root, labels, folder/'pairs.json')
    runs = {n:read_run(root,n) for n in ORDER}
    seeds = accepted(folder/'layout.npz',runs)
    if list(seeds) != [tuple(r['keys']) for r in data['layout']]:
        raise ValueError('Missing layout results')
    updated = {tuple(r['keys']):r['dense'] for r in data['layout'] if r['dense'] is not None}
    for matrix in updated.values():
        R = np.asarray(matrix)[:3,:3]
        if (not np.isfinite(matrix).all() or np.linalg.det(R)<=0 or
                not np.allclose(R.T @ R, np.eye(3),atol=1e-5)
                or not np.allclose(matrix[3],[0,0,0,1])):
            raise ValueError('Malformed dense estimate')
    fits = {**seeds,**updated}
    baseline, refined = [stats([ev.judge(a,b,bank.get((a,b))) for a,b in ev.ids])
                         for bank in (seeds, fits)]
    paired = Counter((a['ok'],b['ok']) for a,b in zip(baseline['rows'],refined['rows']))
    if [(r['query'],r['peer']) for r in data['links']] != list(permutations(ORDER,2)):
        raise ValueError('Missing peer directions')
    original = json.loads((folder/'blind.json').read_bytes())['links']
    if [r['order'] for r in data['links']] != [r['order'] for r in original]:
        raise ValueError('Ranking order changed')
    totals = {}
    for method in ('global','dual'):
        for stage in ('visual','layout','refined','context'):
            totals[method+'_'+stage] = sum((tally(ev,r,method,stage) for r in data['links']), Counter())
    write(out,dict(combined=file_hash(path), refined=refined,
                   gained=paired[False,True], lost=paired[True,False],
                   layout_outputs=len(seeds), replacements=len(updated),
                   reasons=Counter(r['info']['reason'] for r in data['layout']),
                   blind=totals))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('job','labels','out'):
        cli.add_argument(name,type=Path)
    evaluate(**vars(cli.parse_args()))
