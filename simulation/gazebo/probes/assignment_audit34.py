"""E34: change only part assignment at every frozen E30 G placement.

Reproduce the exact E33 N predictions on E32 O trees. Seal all three arms
before judging the union, including E33's J and O for a retrospective check
of losses still missing from N. No labels or reference poses in prediction.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import collab_assignment34 as matcher
import consolidation_audit32 as groups
import independent_audit33 as previous
import part_audit31 as old


BASE = '06bd380b104eba0da190e2902419a99a13e1d363072db681f09156812dd51553'
ARMS = ('N', 'HG', 'GC')
CONTRASTS = tuple(combinations(ARMS, 2))


def sources():
    files = (Path(matcher.__file__), Path(__file__))
    return dict(previous.sources(), **{p.name: old.sim.sha(p) for p in files})


def inputs(args, name):
    """The E33 blind seal binds all controls; E32 binds the trees and poses."""
    directory = args.independent / 'audit33'
    index = old._read(directory / 'seal.json', BASE)
    if index['code'] != previous.sources() or index['baseline'] != previous.BASE:
        raise ValueError('Different E33 evidence')
    controls = old._read(directory / (name + '.json'), index['recordings'][name])
    seal, _, trees = previous.inputs(args, name)
    return seal, controls['checks'], trees


def match(a, b, ids, T):
    rows, affinity, votes, score = {}, {}, {}, {}
    for arm in ARMS:
        report = matcher.correspond(a, b, T, arm)
        previous.budget(a, b, report)
        rows[arm] = [[a.parts[p.i]['local_id'], ids[p.j]] for p in report.pairs]
        affinity[arm] = [p.affinity for p in report.pairs]
        votes[arm] = [p.vote for p in report.pairs]
        score[arm] = report.score
    return dict(rows=rows, affinity=affinity, votes=votes, score=score)


def validate(c, control):
    if (any(c[k] != control[k] for k in ('check', 'q', 't'))
            or any(c[k]['N'] != control[k]['N'] for k in ('rows', 'affinity', 'votes', 'score'))):
        raise ValueError('Different E33 N prediction')
    common = {}
    for arm in ARMS:
        pairs = c['rows'][arm]
        if any(len({pair[k] for pair in pairs}) != len(pairs) for k in (0, 1)):
            raise ValueError('Part assigned twice')
        for pair, weight, vote in zip(pairs, c['affinity'][arm], c['votes'][arm], strict=True):
            if weight < .09 or not 0 <= vote <= weight or common.setdefault(tuple(pair), weight) != weight:
                raise ValueError('Different affinity or invalid vote')


def frozen(frames, pred, trees, controls):
    plan = old.Proposals(frames, pred)
    if len(controls) != pred['G']['stats'].get('placed', 0):
        raise ValueError('Incomplete G placements')
    hosts = {f['id']: f for f in frames}
    query = {c['q'] for c in controls}
    peer = {c['t'] for c in controls}
    left, right = {}, {}
    for key in query | peer:
        view = groups.con.apply(old._raw(hosts[key]), trees[key], 'O')
        if key in query:
            left[key] = matcher.query(view).objects
        if key in peer:
            # Use exactly E33's paid compact representation and part handles.
            _, b, ids = previous.compact(view)
            right[key] = b, ids
    output = []
    for control in controls:
        q, t = control['q'], control['t']
        trace = plan.trace(q, t)
        if trace['reason'] != 'ranked':
            raise ValueError('Not a G search-time placement')
        T = np.linalg.inv(hosts[t]['local']) @ (trace['placement'] @ hosts[q]['local'])
        c = dict(check=control['check'], q=q, t=t, **match(left[q], *right[t], T))
        validate(c, control)
        output.append(c)
    return output


def predict(args, name):
    code = sources()
    seal, controls, digest = inputs(args, name)
    parent = groups.folder(args, name)
    pred = {k: old._read(parent / (k + '.json'), seal['hashes'][k]) for k in ('G', 'S', 'CL')}
    trees = old._read(args.groups / name / 'trees.json', digest)
    frames = old.load_scene(name, args.indoor, old.sim.RUNTIME, receipt=seal['inputs'])
    data = frozen(frames, pred, trees, controls)
    if code != sources():
        raise ValueError('Method changed during audit')
    old._write(args.output / 'audit34' / (name + '.json'),
               dict(name=name, checks=data, code=code, baseline=BASE))
    print(name, len(data), 'fixed checks', flush=True)


def inventory(args):
    code, recordings = sources(), {}
    for name in old.SCENES:
        path = args.output / 'audit34' / (name + '.json')
        digest = old.sim.sha(path)
        row = old._read(path, digest)
        if row['code'] != code or row['baseline'] != BASE or row['name'] != name:
            raise ValueError('Different blind audit')
        recordings[name] = digest
    return dict(code=code, recordings=recordings, baseline=BASE)


def compare(checks, scored):
    """Join by check and both part IDs; never pool parts across placements."""
    verdicts = {(r['check'], r['a'], r['b']): r for r in scored}
    if len(verdicts) != len(scored):
        raise ValueError('Duplicate correspondence verdict')
    rows, changes, labels, prior = defaultdict(list), Counter(), [], []
    for c in checks:
        pairs = {k: set(map(tuple, values)) for k, values in c['rows'].items()}
        all_pairs = set.union(*pairs.values())
        lookup = {p: verdicts.pop((c['check'], *p)) for p in sorted(all_pairs)}
        known = pairs['J'] | pairs['O'] | pairs['N']
        for dest, keys in ((labels, all_pairs), (prior, known)):
            dest.append(dict(q=c['q'], t=c['t'], rows=[
                {k: r[k] for k in ('a', 'b', 'geometry', 'label')}
                for p, r in lookup.items() if p in keys]))
        for a, b in CONTRASTS:
            key = a + b
            pairs[key + '.added'] = pairs[b] - pairs[a]
            pairs[key + '.lost'] = pairs[a] - pairs[b]
            changes[key] += int(pairs[a] != pairs[b])
            changes[key + '.score'] += int(c['score'][a] != c['score'][b])
        missing = pairs['J'] - pairs['O'] - pairs['N']
        pairs['JO.unrecovered'] = missing
        for arm in ('HG', 'GC'):
            pairs[arm + '.recovered'] = missing & pairs[arm]
        for key, items in pairs.items():
            rows[key].extend(lookup[p] for p in items)
    if verdicts:
        raise ValueError('Unbound judgments')
    return rows, changes, labels, prior


def judge(args, name, digest):
    data = old._read(args.output / 'audit34' / (name + '.json'), digest)
    seal, controls, _ = inputs(args, name)
    checks = data['checks']
    for c, control in zip(checks, controls, strict=True):
        validate(c, control)
        c['rows'].update({k: control['rows'][k] for k in ('J', 'O')})
    scored, meta = [], {}
    if checks:
        receipt = seal['inputs']
        frames = old.load_scene(name, args.indoor, old.sim.RUNTIME, receipt=receipt)
        scored, meta = old.assess(name, frames, receipt, previous.union(checks), args.archives)
    rows, changes, labels, prior = compare(checks, scored)
    print(name, len(checks), 'checks', len(scored), 'distinct pairs', flush=True)
    return (rows, changes, labels, meta), prior


def score(args, pool):
    path = args.output / 'audit34' / 'seal.json'
    digest = old.sim.sha(path)
    seal = old._read(path, digest)
    if seal != inventory(args):
        raise ValueError('Audit predictions changed')
    jobs = {k: pool.submit(judge, args, k, seal['recordings'][k]) for k in old.SCENES}
    results, prior = {}, {}
    for name, job in jobs.items():
        results[name], prior[name] = job.result()
    if seal != inventory(args) or old.sim.sha(path) != digest:
        raise ValueError('Changed files during scoring')
    baseline = old._read(old.sim.GAZEBO / 'baselines/object-guided-independent-20261217/audit.json')
    control = dict(seal=BASE, recordings=prior)
    if baseline['seal'] != BASE or sha256(old._encode(control)).hexdigest() != baseline['labels']:
        raise ValueError('Different E33 judgments')
    scenes = {k: previous.summarize([r]) for k, r in results.items()}
    for name, row in scenes.items():
        prev = baseline['scenes'][name]
        if (row['checks'] != prev['checks'] or (row['checks'] and any(
                row['fixed'][k] != prev['fixed'][k] for k in ('J', 'O', 'N', 'JO.unrecovered')))):
            raise ValueError('Different E33 control scores: ' + name)
    cohorts = {key: previous.summarize([r for k, r in results.items() if old.cohort(k) == key])
               for key in ('aria', 'replica', 'maze', 'twins')}
    labels = dict(seal=digest, recordings={k: v[2] for k, v in results.items()})
    audit = dict(seal=digest, baseline=BASE, code=seal['code'], scenes=scenes, cohorts=cohorts,
                 labels=sha256(old._encode(labels)).hexdigest(),
                 references={k: v[3] for k, v in results.items()})
    return {'audit.json': audit, 'labels34.json': labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict', 'seal', 'score', 'check'])
    for key in ('indoor', 'runs', 'mazes', 'parts', 'groups', 'independent', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--archives', type=Path)
    parser.add_argument('--scenes', nargs='+', choices=old.SCENES)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = args.output / 'audit34'
    if args.scenes and args.stage != 'predict':
        parser.error('Only predictions may be sharded')
    if args.stage == 'seal':
        old._write(directory / 'seal.json', inventory(args))
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == 'predict':
            directory.mkdir(exist_ok=True)
            jobs = [pool.submit(predict, args, k) for k in args.scenes or old.SCENES]
            for job in jobs:
                job.result()
            return
        if not args.archives:
            parser.error('Supply Replica ZIP folder via --archives')
        for filename, result in score(args, pool).items():
            path = args.output / filename
            if args.stage == 'check':
                if result != old._read(path):
                    raise ValueError(filename + ' did not reproduce')
            else:
                old._write(path, result)


if __name__ == '__main__':
    main()
