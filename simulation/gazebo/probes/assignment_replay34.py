"""E34 blind replay: three part assignments on the same paid E32 O packets.

Run all six arms from empty histories and wallets. Deferred arms only veto
after search. The E33 N/B rerun must reproduce the archived predictions.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gc
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import struct
import time

import cv2

import collab_assignment34 as assignment
import consolidation_replay32 as groups
import correspondence_replay31 as prior
import independent_replay33 as greedy
import landmark_replay30 as old
from scene_replay27 import digest, dump

NAMES = greedy.NAMES
PAIRS = {'HG':'HD', 'GC':'GD'}
ARMS = tuple(PAIRS) + tuple(PAIRS.values())
METHODS = {'N':'B', **PAIRS}
CONTROLS = ('N','B')


def sources():
    files = [Path(assignment.__file__), Path(__file__)]
    return {**greedy.sources(), **{p.name:digest(p) for p in files}}


def load(args, name, images):
    frames,meta,receipt,parent,controls,older,trees,shadow = greedy.load(args,name,images)
    folder = args.independent/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != greedy.sources() or seal['parent'] != parent
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(greedy.ARMS)):
        raise ValueError('Different E33 control: '+name)
    baselines = groups.read(folder/'baselines.json',seal['baselines'])
    if baselines != {'I':shadow['J'], 'N':shadow['O']}:
        raise ValueError('Different E33 cache shadow')
    hashes = {a:seal['hashes'][a] for a in CONTROLS}
    original = {a:groups.read(folder/(a+'.json'),h) for a,h in hashes.items()}
    return (frames,meta,receipt,sha256(body).hexdigest(),{**controls, **older},trees,
            baselines['N'],hashes,original)


def challenge(method, anchor, runner, ranked, wallet, history, frame, local, remote):
    if (runner,'context') not in wallet.seen:
        return runner
    candidates = [(k,s) for k,s in ranked if k != anchor and (k,'context') in wallet.seen][:12]
    if len(candidates) < 2:
        return runner
    if candidates[0][0] != runner:
        raise ValueError('Changed image control')
    wallet.stats['eligible'] += 1
    pose = history.predict(frame['T_local_camera'])
    if pose is None:
        return runner
    wallet.stats['placed'] += 1
    choices = [(k,s,remote(k)) for k,s in candidates]
    target = assignment.rerank(local(frame['id']),choices,pose,method)
    if target not in {k for k,_ in candidates}:
        raise ValueError('Unavailable runner-up')
    if target != runner:
        wallet.stats['swaps'] += 1
    return target


def check_prefix(wallets):
    base = wallets['N']
    for arm,wallet in wallets.items():
        if (wallet.remaining < 0 or wallet.remaining != base.remaining
                or wallet.seen != base.seen or wallet.payload != base.payload):
            raise ValueError('Different prefix or overspend: '+arm)


def replay(frames, pool, memo):
    # Cache pure descriptions and native function outputs, not eligibility,
    # placement, votes or credit. Service.verify checks payment on every call.
    service = old.Service(frames,memo,pool)
    local = lru_cache(8)(lambda k: assignment.query(service.data[k]))
    remote = lru_cache(512)(lambda k: assignment.describe(service.decoded(k)))
    robots = sorted({f['robot_id'] for f in frames})
    records = {a:old.replay.Decisions('AL',robots) for a in (*CONTROLS,*ARMS)}
    histories = {(a,x,y):old.layout.Placement() for a in METHODS for x,y in records[a].lanes}
    indices = {}

    def lane(job):
        x,y,queries = job
        wallets = {a:r.lanes[x,y] for a,r in records.items()}
        out = []
        for f in queries:
            q = f['id']
            ranked = indices[x].rank(q,indices[y],'global')
            images = [k for k,_ in ranked]
            for a,b in METHODS.items():
                history = histories[a,x,y]
                wallet, shadow = wallets[a], wallets[b]
                picks = old.cache.select(images,wallet)
                targets, fits, delayed = [], [], []
                for slot,k in enumerate(picks):
                    if slot:
                        k = challenge(a,picks[0],k,ranked,wallet,history,f,local,remote)
                    paid = wallet.buy(k,service.lengths[k])
                    if shadow.buy(k,service.lengths[k]) != paid:
                        raise ValueError('Different credit for deferred arm')
                    if not paid:
                        continue
                    targets.append(k)
                    row = service.verify(q,k,wallet)
                    other = service.verify(q,k,shadow)
                    if row is None:
                        continue
                    fit = service.inspect(row,wallet,False)
                    fits.append(fit)
                    delayed.append(service.inspect(other,shadow,True))
                    history.add(q,k,f['T_local_camera'],service.decoded(k)['T_local_camera'],fit)
                out.append((a,[q,y,targets],fits))
                out.append((b,[q,y,targets],delayed))
            check_prefix(wallets)
        return out

    for _, batch in groupby(frames,key=lambda f:f['arrival_s']):
        released = {}
        for f in batch:
            x,q = f['robot_id'],f['id']
            index = indices.setdefault(x,old._GlobalIndex())
            index.add(f)
            size = len(index.encode(q)) + len(struct.pack('<II',*service.lengths[q]))
            for y in robots:
                if x != y:
                    for record in records.values():
                        record.lanes[y,x].advertise(q,size)
            released.setdefault(x,[]).append(f)
        jobs = [(x,y,qs) for x,qs in released.items() for y in sorted(indices) if x != y]
        for rows in pool.map(lane,jobs):
            for a,query,fits in rows:
                records[a].queries.append(query)
                records[a].fits.extend(fits)
    audit = dict(service.audit,pairs=len(service.fits))
    return {a:r.result(frames) for a,r in records.items()},audit


def predict(args, name):
    start = time.monotonic()
    code = sources()
    frames,meta,receipt,parent,controls,trees,shadow,hashes,original = load(args,name,True)
    memo = prior.measurements({**controls, **original})
    maze = name in prior.maze.maze.MAZE
    if maze:
        memo = {k:(v['T_target_source'].tolist() if v['ok'] else None) for k,v in meta.items()}
    print(name,len(frames),'frames',flush=True)
    order = list(groups.image_order(frames))
    batch = [groups.relabel(f,trees[f['id']],'O') for f in frames]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results,audit = replay(batch,pool,memo)
    if maze and audit.get('new',0):
        raise ValueError('Camera pair outside E27 grid')
    for a,h in hashes.items():
        body = json.dumps(results[a],sort_keys=True,allow_nan=False,separators=(',',':'))
        if sha256(body.encode()).hexdigest() != h:
            raise ValueError('E33 prediction drift: '+name+'/'+a)
    baselines = {a:groups.baseline(frames,order,results[a]) for a in PAIRS}
    if any(v != shadow for v in baselines.values()):
        raise ValueError('Different purchases from E33: '+name)
    if sources() != code:
        raise ValueError('Changed code during replay')
    folder = args.out/name
    folder.mkdir(exist_ok=False)
    predictions = {}
    for arm in ARMS:
        path = folder/(arm+'.json')
        dump(path,results[arm])
        predictions[arm] = digest(path)
    dump(folder/'baselines.json',baselines)
    dump(folder/'seal.json',dict(name=name,inputs=receipt,parent=parent,code=code,
                                 hashes=predictions,controls=hashes,audit=audit,
                                 baselines=digest(folder/'baselines.json')))
    print('sealed', name, audit, round(time.monotonic()-start,1),'s',flush=True)


def arguments(cli):
    for key in ('indoor','indoor_run','drives','maze_run','parts','groups','independent','out'):
        cli.add_argument(key,type=Path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument('--scenes',nargs='+',choices=NAMES,default=NAMES)
    cli.add_argument('--workers',type=int,default=2)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    for name in args.scenes:
        predict(args,name)
        gc.collect()
