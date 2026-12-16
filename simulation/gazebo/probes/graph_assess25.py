"""E25 evaluator. Introduce labelled poses only after both predictions are sealed."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from graph_match25 import bank, fit_pairs, load_runs
from graph_stream25 import CHANNELS
from graph_trajectory21 import associations, ate, dense_xyz
from kimera_score import reference
from paired_metrics import eligible, grade, gravity
from paired_prepare import ORDER


def judge(known, keys, T):
    a,b = keys
    if a not in known or b not in known:
        return None
    return grade(np.linalg.inv(known[a]) @ known[b], np.asarray(T))


def stats(rows):
    available = [r for r in rows if r is not None]
    correct = sum(bool(r['ok']) for r in available)
    out = dict(n=len(rows), correct=correct, false=len(available)-correct,
               unknown=len(rows)-len(available))
    if available:
        for unit in ('m', 'deg'):
            errors = np.array([r[unit] for r in available])
            out[unit] = dict(median=float(np.median(errors)), rmse=float(np.sqrt(np.mean(errors**2))),
                             max=float(errors.max()))
    return out


def evaluate(pred, runs, refs, known, cohort):
    rows = pred['rows']
    catalogue = {frozenset(pair) for pair in cohort}
    def rate(i, channel):
        r = rows[i]
        # E20 grades blind requests in query-to-peer direction. Matrix
        # inversion preserves angle but not translation error at a distance.
        return judge(known, r['keys'][::-1], np.linalg.inv(r[channel]['T']))

    def fits(channel):
        ids = [i for i,r in enumerate(rows) if r[channel]]
        inside = [i for i in ids if frozenset(rows[i]['keys']) in catalogue]
        return dict(all=stats([rate(i,channel) for i in ids]),
                    eligible=stats([rate(i,channel) for i in inside]))
    first, proofs = {}, []
    for e in pred['events']:
        errors = [rate(e[k], e['channel']) for k in ('earlier','now')]
        ok = False if any(r and not r['ok'] for r in errors) else (
            None if None in errors else True)
        result = dict(lane=e['lane'], seconds=e['at']*1e-9, channel=e['channel'], ok=ok,
                      keys=[rows[e[k]]['keys'] for k in ('earlier','now')], errors=errors)
        proofs.append(result)
        first.setdefault(tuple(e['lane']), result)

    def decisions(events):
        ok = [e['ok'] for e in events]
        return dict(n=len(ok), correct=ok.count(True), false=ok.count(False), unknown=ok.count(None))

    factors = [rate(f['index'], f['channel']) for f in pred['factors']]
    live = [judge(known,x['keys'],x['T']) for x in pred['samples'] if x['T'] is not None]
    fitted = {k:np.asarray(p) for k,p in pred['final'].items()}
    mode = ('dense','sparse')
    align = {m: {n:associations(runs[n],refs[n],m) for n in ORDER} for m in mode}
    solo = {n:ate({n:runs[n]['xyz']}, align['dense']) for n in ORDER}
    maps = []
    for group in pred['components']:
        xyz = {n:dense_xyz(runs[n], fitted) for n in group}
        maps.append(dict(names=group, **{m:ate(xyz,align[m]) for m in mode}))
    found = {frozenset(r['keys']) for r in rows}
    return dict(eligible=len(cohort), requested=len(rows), accessible=len(catalogue & found),
                correct_retrieved=len({frozenset(r['keys']) for i,r in enumerate(rows)
                    if frozenset(r['keys']) in catalogue and any(
                        r[c] and (rate(i,c) or {}).get('ok') for c in CHANNELS)}),
                fits={c:fits(c) for c in CHANNELS}, first=decisions(first.values()),
                proofs=decisions(proofs), proof_details=proofs, first_details=list(first.values()),
                factors=stats(factors), local=solo, components=maps,
                live=dict(possible=len(pred['samples']), connected=stats(live)))


def recent(items, known, refs):
    scored = []
    for row in items:
        if row['T'] is None:
            continue
        a = row['keys'][0]
        peer = refs[row['peer']].at(row['t'])
        scored.append(None if a not in known or peer is None else grade(
            np.linalg.inv(known[a]) @ gravity(peer),np.asarray(row['T'])))
    return dict(possible=len(items), fresh=sum(r['age'] <= 500_000_000 for r in items),
                estimates=stats(scored))


def assess(job, labels, lib, out, workers, received=False):
    results = job/('received' if received else 'results')
    paths = {k:results/(k+'-frozen.json') for k in ('online','raw')}
    hashes = {k:file_hash(v) for k,v in paths.items()}
    predictions = {k:json.loads(v.read_bytes()) for k,v in paths.items()}
    current = {k:json.loads((results/(k+'-current.json')).read_bytes()) for k in paths}
    for key, pred in predictions.items():
        if (current[key]['source'] != hashes[key] or pred['raw'] != (key=='raw')
                or pred['order'] != file_hash(results/'blind.json')
                or pred['fit_hash'] != file_hash(results/(key+'.json'))
                or pred['rgbd_hash'] != file_hash(results/'rgbd.json')):
            raise ValueError('Different frozen inputs')
    split = results/'split-frozen.json'
    diag = json.loads(split.read_bytes())
    if diag['source'] != hashes['raw'] or diag['factors'] != predictions['raw']['factors']:
        raise ValueError('Different nominal links')
    hashes['split'] = file_hash(split)
    paths['split'] = split
    predictions['split'] = dict(diag, rows=predictions['raw']['rows'])
    current['split'] = dict(rows=diag['current'])

    runs, frames = load_runs(job, received=received)
    refs = {n:reference(labels/(n+'.csv')) for n in ORDER}
    known = {}
    for key,c in frames.items():
        pose = refs[c['name']].at(c['t'])
        if pose is not None:
            known[key] = gravity(pose)
    cohort, total, missing = [], 0, 0
    for a,b in combinations(ORDER,2):
        for q,k in product(runs[a]['ids'],runs[b]['ids']):
            total += 1
            if q not in known or k not in known:
                missing += 1
            elif eligible(np.linalg.inv(known[q]) @ known[k],frames[q]['K'],frames[k]['K']):
                cohort.append((q,k))
    scores = dict(hashes=hashes, references={n:file_hash(labels/(n+'.csv')) for n in ORDER},
                  requests=file_hash(results/'blind.json'), rgbd=file_hash(results/'rgbd.json'),
                  total=total, missing=missing, centres=len(frames), unlabelled=len(frames)-len(known))
    for arm,pred in predictions.items():
        raw = arm == 'raw'
        runs, frames = load_runs(job, raw, received)
        scores[arm] = evaluate(pred,runs,refs,known,cohort)
        scores[arm]['recent'] = recent(current[arm]['rows'], known, refs)
        if arm == 'split':
            continue
        # Separate evaluator-supplied pairs: never feed fits back into discovery.
        rows = fit_pairs(bank(job,raw,frames), cohort, lib, workers)
        scores[arm]['given'] = {c:stats([judge(known,x['keys'],x[c]['T'])
            for x in rows if x[c]]) for c in CHANNELS if c != 'rgbd'}
        scores[arm]['given_any'] = sum(any(x[c] and judge(known,x['keys'],x[c]['T'])['ok']
            for c in CHANNELS if c != 'rgbd') for x in rows)
    # Compare like with like when the arms return different coverage.
    left, right = [current[k]['rows'] for k in ('online','raw')]
    shared = [i for i,(a,b) in enumerate(zip(left,right))
              if a['T'] is not None and b['T'] is not None]
    if (len(left) != len(right) or any(
            (a['at'],a['keys'],a['t']) != (b['at'],b['keys'],b['t'])
            for a,b in zip(left,right))):
        raise ValueError('Different comparisons')
    for arm in current:
        scores[arm]['same_recent'] = recent([current[arm]['rows'][i] for i in shared], known, refs)
    # One common connected subset, chosen by connectivity only. This is
    # a scoring restriction, not a smaller rerun: keep all six inputs.
    subsets = [set(a) & set(b) for a,b in product(
        predictions['online']['components'], predictions['raw']['components'])]
    common = max(subsets, key=len)
    scores['common_drives'] = [n for n in ORDER if n in common]
    for arm, pred in predictions.items():
        runs,_ = load_runs(job, arm == 'raw', received)
        fitted = {k:np.array(T) for k,T in pred['final'].items()}
        xyz = {n:dense_xyz(runs[n],fitted) for n in scores['common_drives']}
        scores[arm]['same_drives'] = {m:ate(xyz,{n:associations(runs[n],refs[n],m) for n in xyz})
                                      for m in ('dense','sparse')}
    if hashes != {k:file_hash(v) for k,v in paths.items()}:
        raise ValueError('Predictions changed')
    write(out,scores)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('job','labels','lib','out'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--received', action='store_true')
    assess(**vars(cli.parse_args()))
