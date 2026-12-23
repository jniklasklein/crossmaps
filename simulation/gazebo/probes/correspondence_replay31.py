"""E31: rerun layout selection under the original E30 packet contract.

G/S must reproduce the archived E30 predictions. J/K change only the
second-view scorer. K, like S, may defer a fit, but does not feed that
extra decision back into placement or search. No references in this process.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gc
from itertools import groupby
import json
from pathlib import Path
import struct
import time

import cv2

import collab_correspondence31 as corr
import landmark_maze30 as maze
import landmark_replay30 as old
import landmark_score30 as checks
from scene_replay27 import digest, dump


ARMS = ('G', 'S', 'J', 'K')
NAMES = (*old.cache.NAMES, *maze.maze.MAZE)


def sources():
    files = [Path(m.__file__) for m in (checks, corr)] + [Path(__file__)]
    return {**maze.sources(), **{p.name:digest(p) for p in files}}


def load(args, name, images):
    if name in maze.maze.MAZE:
        frames, meta, receipt = maze.load(args.drives, name)
        archive, code = args.maze_run, maze.sources()
    else:
        if name in old.cache.SCENES:
            frames, meta, receipt = old.cache.stream(args.indoor/name, images=images)
        else:
            frames, meta, receipt = old.cache.twins.load(name, None)
        archive, code = args.indoor_run, old.sources()
    seal, h, parents = checks._read(archive/name, code)
    if seal['inputs'] != json.loads(json.dumps(receipt)):
        raise ValueError('Different E30 inputs: '+name)
    checks._validate(frames, parents)
    return frames, meta, receipt, h, parents


def measurements(parents):
    """Only deterministic native function outputs, indexed by ordered cameras.

    Only Service.verify may use this memo, after debiting a request. It
    rechecks sampled outcomes (including misses) and runs new pairs natively.
    """
    memo = {}
    for pred in parents.values():
        hits = {(f['q'],f['t']):f['T'] for f in pred['fits']}
        for q, _, targets in pred['queries']:
            for t in targets:
                T = hits.get((q,t))
                if memo.setdefault((q,t), T) != T:
                    raise ValueError('Inconsistent E30 measurements')
    return memo


def challenge(anchor, runner, ranked, wallet, history, q, service, local):
    # Same eligibility and ordering as landmark_replay30.challenge. Only
    # the receiver's own observations can use richer, untransmitted parts.
    if (runner,'context') not in wallet.seen:
        return runner
    candidates = [(k,s) for k,s in ranked if k != anchor and (k,'context') in wallet.seen][:12]
    if len(candidates) < 2:
        return runner
    if candidates[0][0] != runner:
        raise ValueError('Changed image control')
    wallet.stats['eligible'] += 1
    pose = history.predict(service.data[q]['T_local_camera'])
    if pose is None:
        return runner
    wallet.stats['placed'] += 1
    choices = [(k,s,service.features(k)) for k,s in candidates]
    target = corr.rerank(local(q), choices, pose)
    if target not in {k for k,_ in candidates}:
        raise ValueError('Requested an unavailable observation')
    if target != runner:
        wallet.stats['swaps'] += 1
    return target


def schedule(frames, service, pool):
    robots = sorted({f['robot_id'] for f in frames})
    records = {a:old.replay.Decisions('AL', robots) for a in ARMS}
    histories = {(a,x,y):old.layout.Placement() for a in ('G','J')
                 for x in robots for y in robots if x != y}
    indices, sizes = {}, {}
    local = lru_cache(8)(lambda k: corr.query(service.data[k]))

    def lane(job):
        x, y, queries = job
        out = []
        for f in queries:
            q = f['id']
            ranked = indices[x].rank(q, indices[y], 'global')
            images = [k for k,_ in ranked]
            choices = {}
            for arm, record in records.items():
                wallet = record.lanes[x,y]
                history = histories.get((arm,x,y))
                # S reuses G's full choices, K reuses J's, including any
                # blocked first choice. Never label paid order as slot.
                if history is None:
                    picks = choices['G' if arm == 'S' else 'J']
                else:
                    picks = old.cache.select(images, wallet)
                targets, fits = [], []
                for i,key in enumerate(picks):
                    if i and history is not None:
                        args = picks[0], key, ranked, wallet, history, q, service
                        key = (old.challenge('G', *args) if arm == 'G' else
                               challenge(*args, local))
                        picks[i] = key
                    if not wallet.buy(key, sizes[key]):
                        continue
                    targets.append(key)
                    row = service.verify(q, key, wallet)
                    if row is None:
                        continue
                    row = service.inspect(row, wallet, history is None)
                    fits.append(row)
                    if history is not None:
                        history.add(q, key, f['T_local_camera'], service.decoded(key)['T_local_camera'], row)
                choices[arm] = picks
                out.append((record, [q,y,targets], fits))
            for arm in ('S','J','K'):
                left, right = records['G'].lanes[x,y], records[arm].lanes[x,y]
                if left.seen != right.seen or left.payload != right.payload:
                    raise ValueError('Different purchased information: '+arm)
        return out

    for _,batch in groupby(frames, key=lambda f:f['arrival_s']):
        released = {}
        for f in batch:
            x, q = f['robot_id'], f['id']
            index = indices.setdefault(x, old._GlobalIndex())
            index.add(f)
            sizes[q] = service.lengths[q]
            n = len(index.encode(q)) + len(struct.pack('<II', *sizes[q]))
            for y in robots:
                if x != y:
                    for record in records.values():
                        record.lanes[y,x].advertise(q,n)
            released.setdefault(x, []).append(f)
        jobs = [(x,y,qs) for x,qs in released.items() for y in sorted(indices) if x != y]
        for rows in pool.map(lane, jobs):
            for record, query, fits in rows:
                record.queries.append(query)
                record.fits.extend(fits)
    return records


def predict(args, name):
    start = time.monotonic()
    code = sources()
    frames, meta, receipt, parent, parents = load(args, name, True)
    memo = measurements(parents)
    if name in maze.maze.MAZE:
        memo = {k:(v['T_target_source'].tolist() if v['ok'] else None) for k,v in meta.items()}
    print(name, len(frames), 'frames', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        service = old.Service(frames, memo, pool)
        records = schedule(frames, service, pool)
    if name in maze.maze.MAZE and service.audit['new']:
        raise ValueError('Pair outside E27 lookup table')
    results = {a:r.result(frames) for a,r in records.items()}
    for a in ('G','S'):
        if json.loads(json.dumps(results[a])) != parents[a]:
            raise ValueError('E30 control drift: '+name+'/'+a)
    if sources() != code:
        raise ValueError('Prediction code changed during trial')
    folder = args.out/name
    folder.mkdir(exist_ok=False)
    hashes = {}
    for a, pred in results.items():
        dest = folder/(a+'.json')
        dump(dest,pred)
        hashes[a] = digest(dest)
    audit = dict(service.audit, pairs=len(service.fits))
    dump(folder/'seal.json',dict(name=name,inputs=receipt,parent=parent,code=code,
                                 hashes=hashes,audit=audit))
    swapped = sum(x!=y for x,y in zip(results['G']['queries'], results['J']['queries'], strict=True))
    print('sealed', name, swapped, 'different choices', audit, round(time.monotonic()-start,1), 's',flush=True)


def arguments(cli):
    for key in ('indoor','indoor_run','drives','maze_run','out'):
        cli.add_argument(key, type=Path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument('--scenes', nargs='+', choices=NAMES, default=NAMES)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    for name in args.scenes:
        predict(args,name)
        gc.collect()
