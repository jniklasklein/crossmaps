"""E29: frozen-input replay of the distributed memory scheduler.

No labels, shared map or prior optimized poses. Pair computation may be
memoized; knowledge that a pair was scheduled or fit is never a search input.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import argparse
import time

import cv2
import numpy as np

import collab_distributed29 as protocol
import collab_memory29
import collab_hypotheses29
import collab_scene_pipeline as pipe
import collab_geometry
import indoor_predict28
import indoor_arms28
import scene_maze27
from scene_backend27 import solve
from scene_replay27 import digest, dump


def sources():
    files = [Path(m.__file__) for m in (protocol, collab_memory29, collab_hypotheses29,
                                       scene_maze27)] + [Path(__file__)]
    return dict(indoor_predict28.fingerprint(), **{p.name: digest(p) for p in files})


def native_memo(folder, receipt):
    """Reuse the same deterministic directed RGB-D function, not E28 decisions."""
    seal, predictions = indoor_arms28.read_predictions(folder/'predictions')
    if seal['inputs'] != receipt:
        raise ValueError('Different captures, motion, features or verifier')
    measured = {}
    for pred in predictions.values():
        good = {(f['q'],f['t']): f['T'] for f in pred['fits']}
        for q, _, targets in pred['queries']:
            for t in targets:
                T = good.get((q,t))
                if measured.setdefault((q,t), T) != T:
                    raise ValueError('Inconsistent native function')
    return measured


class Evidence:
    def __init__(self, frames, memo, pool):
        self.data = {f['id']:f for f in frames}
        self.packets = dict(pool.map(lambda f:(f['id'], pipe.pack(f)), frames))
        if len(self.data) != len(frames):
            raise ValueError('Repeated camera key')
        self.lengths = {k:tuple(map(len,packet)) for k,packet in self.packets.items()}
        self.mono = lru_cache(maxsize=64)(lambda k: pipe.unpack(self.packets[k][0]))
        self.memo = memo
        self.fits = {}
        self.audit = Counter()

    def native(self, q, t):
        measured = collab_geometry.verify_rgbd(self.data[q], self.mono(t), **pipe.VERIFY)
        return np.asarray(measured['T_target_source']).tolist() if measured['ok'] else None

    def verify(self, q, t, wallet):
        # Concurrent jobs are disjoint query-peer lanes; settings for a
        # single lane execute in sequence, sharing math but never credit.
        if (t,'geometry') not in wallet.seen:
            raise ValueError('Unpaid geometry')
        k = q,t
        if k not in self.fits:
            if k in self.memo:
                T = self.memo[k]
                self.audit['memo'] += 1
                # Check the first hit and miss and a deterministic sample.
                tag = 'audit_positive' if T is not None else 'audit_negative'
                if not self.audit[tag] or sum((q+t).encode()) % 127 == 0:
                    actual = self.native(q,t)
                    if ((actual is None) != (T is None) or T is not None and
                            not np.allclose(T,actual,atol=1e-8,rtol=0)):
                        raise ValueError('RGB-D verifier changed')
                    self.audit[tag] += 1
            else:
                T = self.native(q,t)
                self.audit['new'] += 1
            self.fits[k] = None if T is None else dict(q=q,t=t,T=T)
        row = self.fits[k]
        if row is not None:
            wallet.context(t, self.lengths[t])
            if 'context' not in row:
                row['context'] = pipe.assess(self.data[q], pipe.unpack(*self.packets[t]), row['T'])
        return row


class Decisions:
    def __init__(self, arm, robots):
        self.arm = arm
        self.lanes = {(a,b):protocol.Wallet(arm.endswith('L'))
                      for a in robots for b in robots if a!=b}
        self.fits, self.queries, self.modes = [], [], []

    def result(self, frames):
        kept = [(f['q'],f['t'],f['T']) for f in self.fits if not f['context']['veto']]
        bill = sum((w.payload for w in self.lanes.values()),Counter())
        stats = sum((w.stats for w in self.lanes.values()),Counter())
        return dict(queries=self.queries, fits=self.fits, rows=kept, modes=self.modes,
                    wire=dict(bill), bytes=sum(bill.values()), stats=dict(stats),
                    **solve(frames, kept))


def schedule(frames, evidence, pool):
    robots = sorted({f['robot_id'] for f in frames})
    archives = {}
    arms = [Decisions(a, robots) for a in protocol.ARMS]

    def lane_job(job):
        a,b,queries = job
        own, other = archives[a], archives[b]
        results = []
        for f in queries:
            q = f['id']
            images, poses = protocol.shortlist(own, other, q)
            for record in arms:
                wallet = record.lanes[a,b]
                targets, fits = protocol.request(record.arm, wallet, f, own, other,
                                                 images, poses, evidence.verify)
                modes = [h.T.tolist() for h in poses] if record.arm == 'Q' else []
                results.append((record,q,b,targets,fits,modes))
        return results

    last = -np.inf
    done = 0
    for stamp,group in groupby(frames, key=lambda x:x['arrival_s']):
        if not np.isfinite(stamp) or stamp <= last:
            raise ValueError('Out of order release')
        last = stamp
        batch = list(group)
        released = {}
        for f in batch:
            a, k = f['robot_id'], f['id']
            if a not in archives:
                archives[a] = protocol.Archive(f)
            lengths = archives[a].add(f, evidence.lengths[k])
            for record in arms:
                for subscriber in robots:
                    if subscriber != a:
                        record.lanes[subscriber,a].advertise(k, lengths[record.arm[0]!='A'])
            released.setdefault(a,[]).append(f)
        jobs = [(a,b,qs) for a,qs in released.items() for b in sorted(archives) if a!=b]
        for rows in pool.map(lane_job, jobs):
            for record,q,b,targets,fits,modes in rows:
                record.queries.append([q,b,targets])
                record.fits.extend(fits)
                if record.arm == 'Q':
                    record.modes.append([q,b,next(reversed(archives[b].peer.views)),modes])
        done += len(batch)
        if done//40 > (done-len(batch))//40 or done==len(frames):
            print('views',done,'/',len(frames),'native pairs',len(evidence.fits),flush=True)
    return arms


def run(indoor, out, name, workers=5):
    start = time.monotonic()
    cv2.setNumThreads(1)
    code = sources()
    if name in scene_maze27.CLIPS:
        frames, _, receipt = scene_maze27.load(name, None)
        memo = {}
    elif name in indoor_predict28.SCENES:
        folder = indoor/name
        frames, _, receipt = indoor_predict28.stream(folder)
        memo = native_memo(folder, receipt)
    else:
        raise ValueError('Unknown scene')
    print(name, len(frames), 'captures', len(memo), 'memo entries', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        evidence = Evidence(frames,memo,pool)
        arms = schedule(frames,evidence,pool)
    hashes = {}
    dest = out/name
    dest.mkdir(exist_ok=False)
    for record in arms:
        result = record.result(frames)
        path = dest/(record.arm+'.json')
        dump(path,result)
        hashes[record.arm] = digest(path)
        print(name,record.arm,len(result['queries']),result['bytes'],result['stats'],flush=True)
    if sources() != code:
        raise ValueError('Prediction code changed during trial')
    dump(dest/'seal.json',dict(name=name,inputs=receipt,code=code,hashes=hashes,
                               audit=dict(evidence.audit,pairs=len(evidence.fits))))
    print('sealed', name, round(time.monotonic()-start,1), 'seconds',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indoor', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('name')
    cli.add_argument('--workers', type=int, default=5)
    run(**vars(cli.parse_args()))
