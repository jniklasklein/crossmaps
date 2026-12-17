"""Exploratory E29 control: AL with a cached whole-image runner-up (CL).

Run 'predict' on every scene before 'score'. Only the second choice changes.
The image directory, credit, native verifier, scene veto and solver match AL.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import struct

import cv2
import memory_replay29 as replay
from collab_retrieval_exchange import _GlobalIndex
from indoor_predict28 import SCENES, stream
import scene_maze27 as twins
from scene_replay27 import digest, dump


NAMES = (*SCENES, *twins.CLIPS)


def sources():
    return {**replay.sources(), Path(__file__).name: digest(Path(__file__))}


def select(images, wallet):
    """Keep the first, then prefer the best *other* previously paid geometry."""
    for key in images[1:]:
        if (key, 'geometry') in wallet.seen:
            return images[:1] + [key]
    return images[:2]


def predict(indoor, out, name):
    code = sources()
    if name in SCENES:
        frames, _, receipt = stream(indoor/name)
        memo = replay.native_memo(indoor/name, receipt)
    else:
        frames, _, receipt = twins.load(name, None)
        memo = {}
    robots = sorted({f['robot_id'] for f in frames})
    record = replay.Decisions('AL', robots)
    indices, sizes = {}, {}

    def lane(job):
        a, b, frames_a = job
        wallet = record.lanes[a,b]
        rows = []
        for frame in frames_a:
            q = frame['id']
            images = [key for key, _ in indices[a].rank(q, indices[b], 'global')]
            choices = select(images, wallet)
            targets, fits = [], []
            if choices != images[:2]:
                wallet.stats['changed'] += 1
            for t in choices:
                if not wallet.buy(t, sizes[t]):
                    continue
                if t not in images[:2]:
                    wallet.stats['changed_paid'] += 1
                targets.append(t)
                fit = evidence.verify(q, t, wallet)
                if fit is not None:
                    fits.append(fit)
            rows.append(([q,b,targets], fits))
        return rows

    with ThreadPoolExecutor(max_workers=3) as pool:
        evidence = replay.Evidence(frames, memo, pool)
        for _, group in groupby(frames, key=lambda x:x['arrival_s']):
            released = {}
            for frame in group:
                a, k = frame['robot_id'], frame['id']
                index = indices.setdefault(a, _GlobalIndex())
                index.add(frame)
                packet = index.encode(k)
                sizes[k] = evidence.lengths[k]
                size = len(packet) + len(struct.pack('<II', *sizes[k]))
                for b in robots:
                    if a!=b:
                        record.lanes[b,a].advertise(k, size)
                released.setdefault(a, []).append(frame)
            jobs = [(a,b,qs) for a,qs in released.items() for b in sorted(indices) if a!=b]
            for rows in pool.map(lane, jobs):
                for query, fits in rows:
                    record.queries.append(query)
                    record.fits.extend(fits)
    if sources() != code or any(w.remaining < 0 for w in record.lanes.values()):
        raise ValueError('Different sources or overspend')
    dst = out/name
    dst.mkdir(exist_ok=False)
    dump(dst/'CL.json', record.result(frames))
    dump(dst/'seal.json', dict(name=name, inputs=receipt, code=code,
                               hashes={'CL': digest(dst/'CL.json')}))
    print('sealed', name, len(record.queries), flush=True)


def score(indoor, out):
    import memory_score29 as judge
    from indoor_evaluate28 import check, reference
    from indoor_score28 import score_scene

    check()
    code = sources()
    sealed = {}
    for name in NAMES:
        dst = out/name
        seal = json.loads((dst/'seal.json').read_bytes())
        if (seal['name'] != name or seal['code'] != code
                or seal['hashes']['CL'] != digest(dst/'CL.json')):
            raise ValueError('Different code or predictions')
        pred = json.loads((dst/'CL.json').read_bytes())
        frames, local, receipt = (stream(indoor/name, images=False) if name in SCENES
                                  else twins.load(name, None))
        if seal['inputs'] != json.loads(json.dumps(receipt)):
            raise ValueError('Changed inputs')
        views = {f['id']:f for f in frames}
        owners = {f['robot_id'] for f in frames}
        released = {r:min(f['arrival_s'] for f in frames if f['robot_id']==r) for r in owners}
        keys = {(f['id'],r) for f in frames for r,t in released.items()
                if r != f['robot_id'] and t <= f['arrival_s']}
        if (len(pred['queries']) != len(keys) or pred['bytes'] != sum(pred['wire'].values())
                or pred['bytes'] > judge.PER_VIEW*len(frames)*(len(owners)-1)):
            raise ValueError('Wrong schedule or bytes')
        for q,r,targets in pred['queries']:
            keys.remove((q,r))
            if (len(targets) > 2 or len(targets) != len(set(targets))
                    or any(views[t]['robot_id'] != r or views[t]['arrival_s'] > views[q]['arrival_s']
                           for t in targets)):
                raise ValueError('Wrong target')
        sealed[name] = pred, frames, local, receipt, digest(dst/'seal.json')

    results = {}
    for name,(pred, frames, local, receipt, seal_hash) in sealed.items():
        if name in SCENES:
            # E28 judges each slot independently. Supply the same CL result
            # six times; retain only the first slot and no between-arm contrasts.
            raw = score_scene(dict.fromkeys('ABCDER', pred), frames, local, reference(name))
            row = raw['arms']['A']
            row['stats'] = pred['stats']
        else:
            bounds = twins.negative_bounds(name, frames, receipt)
            row = judge._negative({'CL':pred}, frames, bounds)['arms']['CL']
        results[name] = dict(seal=seal_hash, arms={'CL':row})
        print(name, row['hits'], row['good_links'], row['first']['wrong'], flush=True)
    cohorts = {}
    for group,names in judge.GROUPS.items():
        rows = [results[name]['arms']['CL'] for name in names]
        totals = {k:sum(r[k] for r in rows) for k in
                  ('queries','hits','checks','empty','bytes','good_links','wrong_links')}
        for k in ('wire','stats','kept','first','proofs','factors'):
            totals[k] = judge._sum_counts(r[k] for r in rows)
        if names[0] in SCENES:
            team = [r['full']['team_m'] for r in rows]
            totals['team_m'] = None if None in team else sum(team)/len(team)
            totals['supported'] = sum(r['supported_team_s'] is not None for r in rows)
        cohorts[group] = dict(arms={'CL':totals})
    return dict(code=code, judge=digest(Path(judge.__file__)), results=results, cohorts=cohorts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['predict','score','check'])
    cli.add_argument('indoor', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.stage == 'predict':
        for name in NAMES:
            predict(args.indoor, args.out, name)
    else:
        report = score(args.indoor, args.out)
        path = args.out/'cache.json'
        if args.stage == 'score':
            with path.open('x') as output:
                json.dump(report, output, allow_nan=False, sort_keys=True, indent=2)
                output.write('\n')
        elif report != json.loads(path.read_bytes()):
            raise ValueError('Different CL result')
