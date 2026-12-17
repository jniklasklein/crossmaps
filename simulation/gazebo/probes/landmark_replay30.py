"""E30 blind replay: isolate object layout from requests, cache and checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import struct
import time

import cv2
import numpy as np

import collab_cached_layout30 as layout
import collab_landmarks30
import collab_witness30 as witness
from collab_retrieval_exchange import _GlobalIndex
import collab_scene_pipeline as pipe
import memory_cache29 as cache
import memory_replay29 as replay
from scene_replay27 import digest, dump

ARMS = ('CL','V','P','G','U','W','S','X')


def sources():
    files = [Path(m.__file__) for m in (layout, collab_landmarks30, witness)]
    files.append(Path(__file__))
    return {**cache.sources(), **{p.name:digest(p) for p in files}}


def native_cache(root, name, receipt):
    """Reuse only the original deterministic native RGB-D fit, never a decision."""
    if name not in cache.SCENES:
        return {}
    memo = replay.native_memo(root/name,receipt)
    return memo


class Service(replay.Evidence):
    def __init__(self, frames, memo, pool):
        super().__init__(frames,memo,pool)
        self.decoded = lru_cache(maxsize=96)(lambda k: pipe.unpack(*self.packets[k]))
        self.features = lru_cache(maxsize=512)(lambda k: layout.describe(self.decoded(k)))
        self.witness = {}

    def inspect(self, row, wallet, defer):
        q, t = row['q'], row['t']
        if (t,'context') not in wallet.seen:
            raise ValueError('Unpaid context')
        if (q,t) not in self.witness:
            self.witness[q,t] = witness.assess(self.decoded(q),self.decoded(t),np.asarray(row['T']))
        result = self.witness[q,t]
        old = row['context']['veto']
        conflict = not old and result['veto']
        pending = defer and not old and not conflict and result['ambiguous']
        if conflict:
            wallet.stats['conflicts'] += 1
        if pending:
            wallet.stats['deferred'] += 1
        context = dict(row['context'], veto=bool(old or conflict or pending),
                       deferred=bool(pending), witness=result)
        return dict(row,context=context)


def challenge(arm, anchor, runner, ranked, wallet, history, q, service):
    # Complete cached geometry *and* colour on both sides of any substitution.
    if (runner,'context') not in wallet.seen:
        return runner
    candidates = [(k,s) for k,s in ranked if k != anchor and (k,'context') in wallet.seen][:12]
    if len(candidates) < 2:
        return runner
    if candidates[0][0] != runner:
        raise ValueError('Changed image control')
    wallet.stats['eligible'] += 1
    query = service.features(q)
    pose = history.predict(query.pose)
    if pose is None:
        return runner
    wallet.stats['placed'] += 1
    choices = [(k,s,service.features(k)) for k,s in candidates]
    target = layout.rerank(query,choices,pose,objects=arm=='G')
    if target != runner:
        wallet.stats['swaps'] += 1
    return target


def schedule(frames, service, pool):
    robots = sorted({f['robot_id'] for f in frames})
    # S/X measure deferral after the identical G/W purchases, so never
    # feed their extra filter back into earlier ranking.
    records = {a:replay.Decisions('AL' if a not in ('U','W','X') else 'A', robots)
               for a in ARMS}
    histories = {(a,x,y):layout.Placement() for a in ('P','G')
                 for x in robots for y in robots if x!=y}
    indices, sizes = {}, {}

    def lane(job):
        x,y,queries = job
        out = []
        for f in queries:
            q = f['id']
            ranked = indices[x].rank(q,indices[y],'global')
            images = [k for k,_ in ranked]
            choices = {}
            for arm,record in records.items():
                wallet = record.lanes[x,y]
                if arm in ('S','X'):
                    picks = choices['G' if arm=='S' else 'W']
                else:
                    picks = images[:2] if arm in ('U','W') else cache.select(images,wallet)
                history = histories.get((arm,x,y))
                targets, fits = [], []
                for i,key in enumerate(picks):
                    if i and history is not None:
                        key = challenge(arm,picks[0],key,ranked,wallet,history,q,service)
                        picks[i] = key
                    if not wallet.buy(key,sizes[key]):
                        continue
                    targets.append(key)
                    row = service.verify(q,key,wallet)
                    if row is None:
                        continue
                    if arm not in ('CL','U'):
                        row = service.inspect(row,wallet,arm in ('S','X'))
                    fits.append(row)
                    if history is not None:
                        history.add(q,key,f['T_local_camera'],
                                    service.decoded(key)['T_local_camera'],row)
                choices[arm] = picks
                out.append((record,[q,y,targets],fits))
        return out

    for _,group in groupby(frames,key=lambda f:f['arrival_s']):
        released = {}
        for f in group:
            x,q = f['robot_id'],f['id']
            index = indices.setdefault(x,_GlobalIndex())
            index.add(f)
            sizes[q] = service.lengths[q]
            n = len(index.encode(q)) + len(struct.pack('<II',*sizes[q]))
            for y in robots:
                if x!=y:
                    for record in records.values():
                        record.lanes[y,x].advertise(q,n)
            released.setdefault(x,[]).append(f)
        jobs = [(x,y,qs) for x,qs in released.items() for y in sorted(indices) if x!=y]
        for batch in pool.map(lane,jobs):
            for record,query,fits in batch:
                record.queries.append(query)
                record.fits.extend(fits)
        # Exact prefix parity, not merely the same cap across a whole run.
        for x,y,_ in jobs:
            for a,b in (('CL','V'),('CL','P'),('CL','G'),('CL','S'),('U','W'),('U','X')):
                left,right = records[a].lanes[x,y],records[b].lanes[x,y]
                if left.seen != right.seen or left.payload != right.payload:
                    raise ValueError(f'Changed purchases in {a} vs {b}')
    return records


def run(indoor, out, name, workers=4):
    cv2.setNumThreads(1)
    start = time.monotonic()
    code = sources()
    if name not in cache.NAMES:
        raise ValueError('Unknown recording')
    frames,_,receipt = (cache.stream(indoor/name) if name in cache.SCENES
                        else cache.twins.load(name,None))
    print(name,len(frames),'keyframes',flush=True)
    memo = native_cache(indoor,name,receipt)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        service = Service(frames,memo,pool)
        records = schedule(frames,service,pool)
    dest = out/name
    dest.mkdir(exist_ok=False)
    hashes = {}
    for arm,record in records.items():
        path = dest/(arm+'.json')
        result = record.result(frames)
        dump(path,result)
        hashes[arm] = digest(path)
        print(name,arm,result['bytes'],result['stats'],flush=True)
    if sources() != code:
        raise ValueError('Prediction code changed during trial')
    dump(dest/'seal.json',dict(name=name,inputs=receipt,code=code,hashes=hashes,
                               audit=dict(service.audit,pairs=len(service.fits))))
    print('sealed', name, round(time.monotonic()-start,1), 'seconds',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indoor', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('name')
    cli.add_argument('--workers', type=int, default=4)
    run(**vars(cli.parse_args()))
