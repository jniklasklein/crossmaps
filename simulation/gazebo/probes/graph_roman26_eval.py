"""E26: freeze, then separately score native registration on our supplied vertices.

Place a single solver in E25's 'graph' slot without changing the proof policy.
The full E25 architecture, including its non-graph channels, is a reference,
not a like-for-like semantic-only baseline.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from graph_current25 import current
from graph_match25 import load_runs, requests
from graph_stream25 import proofs, replay, thumbnails
from paired_prepare import ORDER, dumps


def arm(raw, ordered, frames):
    if [tuple(r['keys']) for r in raw] != ordered:
        raise ValueError('Different blind schedule')
    rows = []
    for r in raw:
        fit = r['roman']
        if fit:
            for ids, key in zip(fit['support'], r['keys'], strict=True):
                if not ids or min(ids) < 0 or max(ids) > frames[key]['index']:
                    raise ValueError('Unreleased support')
        rows.append(dict(keys=r['keys'], graph=fit, local=None, texture=None, rgbd=None))
    return rows


def freeze(job, out):
    _, frames = load_runs(job, raw=True, received=True)
    runs, corrected = load_runs(job, raw=False, received=True)
    ordered = list(requests(job, frames, received=True))
    views = thumbnails(job, frames)
    schedule = file_hash(job/'received'/'blind.json')
    cutoff = sorted(c['elapsed_ns'] for c in frames.values())[len(frames)//2]
    less = {k:c for k,c in frames.items() if c['elapsed_ns'] <= cutoff}
    sources = {}
    for mode, prefix in [('shape','shape-'), ('wide',''), ('near','near-')]:
        metadata = out/('shape-manifest.json' if mode=='shape' else 'manifest.json')
        manifest = json.loads(metadata.read_bytes())
        filename = out/(prefix+'rows.json')
        if (schedule != manifest['blind_sha256'] or file_hash(filename)
                != manifest['windows']['near' if mode=='near' else 'wide']['responses']):
            raise ValueError('Modified predictions')
        rows = arm(json.loads(filename.read_bytes()), ordered, frames)
        events = proofs(rows, frames, views)
        stream = replay(rows, events, corrected)
        earlier = [r for r in rows if r['keys'][0] in less]
        small = proofs(earlier, less, {k:views[k] for k in less})
        if small != [e for e in events if e['at'] <= cutoff]:
            raise ValueError('Future proof affected prefix')
        subset = replay(earlier, small, {k:corrected[k] for k in less})
        if dumps(subset['samples']) != dumps([s for s in stream['samples'] if s['at'] <= cutoff]):
            raise ValueError('Future loops affected a released estimate')
        sources[mode] = dict(stream, rows=rows, source=file_hash(metadata),
                             current=current(runs, corrected, stream['samples']))
        print(mode, len(events), 'proofs', len(stream['factors']), 'factors')
    write(out/'frozen.json', sources)


def changed_bridges(predictions, nominal, known):
    """Post hoc: remeasure each proof on a lane present in just one arm."""
    from graph_cycle20 import cycle_errors
    from graph_assess25 import judge
    changes = []
    for mode, other in [('shape','wide'), ('wide','shape')]:
        lanes = {frozenset(e['lane']) for e in predictions[other]['events']}
        for event in predictions[mode]['events']:
            if frozenset(event['lane']) in lanes:
                continue
            entry = dict(confirmed=mode, lane=event['lane'])
            for name in (mode,other):
                rows = [predictions[name]['rows'][event[k]] for k in ('earlier','now')]
                if not all(r['graph'] for r in rows):
                    entry[name] = None
                    continue
                motions, grades = [], []
                for r in rows:
                    a,b = r['keys']
                    pose = np.linalg.inv(r['graph']['T'])
                    motions.append(nominal[b]['level'] @ pose @ np.linalg.inv(nominal[a]['level']))
                    grades.append(judge(known,[b,a],pose))
                endpoints = [np.stack([nominal[r['keys'][i]]['camera'][:,3] for r in rows])
                             for i in (0,1)]
                _, disagreement = cycle_errors(*motions, *endpoints)
                shared = [len(set(i)&set(j)) for i,j in zip(
                    rows[0]['graph']['support'],rows[1]['graph']['support'])]
                entry[name] = dict(count=[r['graph']['count'] for r in rows], common=shared,
                                   disagreement_m=disagreement,
                                   scored=[None if g is None else g['ok'] for g in grades])
            changes.append(entry)
    return changes


def score(job, out, labels):
    from graph_assess25 import evaluate, judge, recent
    from kimera_score import reference
    from paired_metrics import gravity, eligible
    predictions = json.loads((out/'frozen.json').read_bytes())
    summary = dict(frozen_sha256=file_hash(out/'frozen.json'), arms={})
    runs, frames = load_runs(job, raw=False, received=True)
    refs = {n:reference(labels/(n+'.csv')) for n in ORDER}
    known = {}
    for k,c in frames.items():
        pose = refs[c['name']].at(c['t'])
        if pose is not None:
            known[k] = gravity(pose)
    cohort = [(q,k) for a,b in combinations(ORDER,2)
              for q,k in product(runs[a]['ids'],runs[b]['ids'])
              if q in known and k in known and eligible(
                  np.linalg.inv(known[q])@known[k], frames[q]['K'], frames[k]['K'])]
    summary['eligible'] = len(cohort)
    sets = {}
    for mode, pred in predictions.items():
        result = evaluate(pred, runs, refs, known, cohort)
        summary['arms'][mode] = dict(
            returned=result['fits']['graph'], first=result['first'], proofs=result['proofs'],
            factors=result['factors'], components=[dict(names=m['names'], sparse=m['sparse'])
                                                 for m in result['components']],
            live=recent(pred['current'], known, refs))
        sets[mode] = {i for i,r in enumerate(pred['rows']) if r['graph'] is not None and
                      (judge(known,r['keys'][::-1],np.linalg.inv(r['graph']['T'])) or {}).get('ok')}
    summary['correct_blind_fits'] = dict(
        both=len(sets['shape'] & sets['wide']),
        shape_only=len(sets['shape'] - sets['wide']), with_clip_only=len(sets['wide'] - sets['shape']))
    _, nominal = load_runs(job, raw=True, received=True)
    summary['changed_links'] = changed_bridges(predictions, nominal, known)
    write(out/'score.json', summary)


def report(out, path):
    """Keep only aggregated evidence and replay fingerprints."""
    data = {n:json.loads((out/(n+'.json')).read_bytes())
            for n in ('clip-audit', 'manifest', 'shape-manifest', 'timing', 'score')}
    if data['score']['frozen_sha256'] != file_hash(out/'frozen.json'):
        raise ValueError('Different frozen predictions')
    if data['manifest']['blind_sha256'] != data['shape-manifest']['blind_sha256']:
        raise ValueError('Ablation schedule changed')
    for mode, pred in json.loads((out/'frozen.json').read_bytes()).items():
        src = out/('shape-manifest.json' if mode=='shape' else 'manifest.json')
        if pred['source'] != file_hash(src):
            raise ValueError('Different solver inputs')
    with path.open('x') as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('out', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--labels', type=Path)
    mode.add_argument('--report', type=Path)
    args = cli.parse_args()
    if args.report:
        report(args.out, args.report)
    elif args.labels:
        score(args.job, args.out, args.labels)
    else:
        freeze(args.job, args.out)
