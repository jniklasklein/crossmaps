"""E33 blind replay: change only the part score for a paid runner-up.

I/Y retain E32 J's original local hierarchy. N/B use E32 O's sealed
hierarchy. In both pairs the second arm defers ambiguity, never feeding
its extra veto back into placement. No references in this process.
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

import collab_independent33 as independent
import consolidation_replay32 as groups
import correspondence_replay31 as prior
import landmark_replay30 as old
from scene_replay27 import digest, dump

PAIRS = {'I':'Y', 'N':'B'}
ARMS = tuple(PAIRS) + tuple(PAIRS.values())
CONTROLS = {'I':'J', 'N':'O', 'Y':'K', 'B':'H'}
NAMES = groups.NAMES


def sources():
    files = [Path(independent.__file__), Path(__file__)]
    return {**groups.sources(), **{p.name:digest(p) for p in files}}


def load(args, name, images):
    frames, meta, receipt, parent, controls, parts = groups.load(args,name,images)
    folder = args.groups/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != groups.sources() or seal['parent'] != parent
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(groups.ARMS)):
        raise ValueError('Different E32 control: '+name)
    trees = groups.read(folder/'trees.json',seal['trees'])
    if set(trees) != {f['id'] for f in frames}:
        raise ValueError('Wrong hierarchy inventory')
    baselines = groups.read(folder/'baselines.json',seal['baselines'])
    if set(baselines) != set(groups.PAIRS) or baselines['J'] != controls['CL']['queries']:
        raise ValueError('Wrong baseline inventory')
    preds = {a:groups.read(folder/(a+'.json'),seal['hashes'][a]) for a in CONTROLS.values()}
    if any(preds[k] != p for k,p in parts.items()):
        raise ValueError('Different E31 control')
    return frames, meta, receipt, sha256(body).hexdigest(), controls, preds, trees, baselines


def challenge(anchor, runner, ranked, wallet, history, frame, local, remote):
    """Frozen E31 eligibility. Decode only complete, subscriber-paid peers."""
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
    target = independent.rerank(local(frame['id']),choices,pose)
    if target not in {k for k,_ in candidates}:
        raise ValueError('Unavailable runner-up')
    if target != runner:
        wallet.stats['swaps'] += 1
    return target


def replay(frames, pool, memo):
    service = old.Service(frames,memo,pool)
    local = lru_cache(8)(lambda k: independent.query(service.data[k]))
    remote = lru_cache(512)(lambda k: independent.describe(service.decoded(k)))
    robots = sorted({f['robot_id'] for f in frames})
    primary, deferred = [old.replay.Decisions('AL',robots) for _ in range(2)]
    histories = {lane:old.layout.Placement() for lane in primary.lanes}
    indices = {}

    def lane(job):
        x,y,queries = job
        history = histories[x,y]
        wallet, shadow = primary.lanes[x,y], deferred.lanes[x,y]
        out = []
        for f in queries:
            q = f['id']
            ranked = indices[x].rank(q,indices[y],'global')
            picks = old.cache.select([k for k,_ in ranked],wallet)
            targets, fits, delayed = [], [], []
            for slot,k in enumerate(picks):
                if slot:
                    k = challenge(picks[0],k,ranked,wallet,history,f,local,remote)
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
            if wallet.seen != shadow.seen or wallet.payload != shadow.payload or wallet.remaining < 0:
                raise ValueError('Different prefixes or overspend')
            out.append(([q,y,targets],fits,delayed))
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
                    for record in (primary,deferred):
                        record.lanes[y,x].advertise(q,size)
            released.setdefault(x,[]).append(f)
        jobs = [(x,y,qs) for x,qs in released.items() for y in sorted(indices) if x != y]
        for rows in pool.map(lane,jobs):
            for query,fits,delayed in rows:
                primary.queries.append(query)
                primary.fits.extend(fits)
                deferred.queries.append(query)
                deferred.fits.extend(delayed)
    audit = dict(service.audit,pairs=len(service.fits))
    return primary.result(frames), deferred.result(frames), audit


def predict(args, name):
    start = time.monotonic()
    code = sources()
    frames, meta, receipt, parent, controls, original, trees, shadow = load(args,name,True)
    memo = prior.measurements({**controls, **original})
    maze = name in prior.maze.maze.MAZE
    if maze:
        memo = {k:(v['T_target_source'].tolist() if v['ok'] else None) for k,v in meta.items()}
    print(name,len(frames),'frames',flush=True)
    order = list(groups.image_order(frames))
    results, baselines, audit = {}, {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for a,b in PAIRS.items():
            stage = CONTROLS[a]
            batch = frames if stage == 'J' else [
                groups.relabel(f,trees[f['id']],stage) for f in frames]
            results[a],results[b],audit[a] = replay(batch,pool,memo)
            if maze and audit[a].get('new',0):
                raise ValueError('Camera pair outside E27 grid')
            baselines[a] = groups.baseline(frames,order,results[a])
            if (baselines[a] != shadow[stage] or
                    any(results[k]['wire'] != original[CONTROLS[k]]['wire'] for k in (a,b))):
                raise ValueError('Different purchases from E32: '+name+'/'+a)
            gc.collect()
            print(name,a,b,results[a]['bytes'],'bytes',round(time.monotonic()-start,1),'s',flush=True)
    if sources() != code:
        raise ValueError('Changed code during replay')
    folder = args.out/name
    folder.mkdir(exist_ok=False)
    hashes = {}
    for arm in ARMS:
        path = folder/(arm+'.json')
        dump(path,results[arm])
        hashes[arm] = digest(path)
    dump(folder/'baselines.json',baselines)
    dump(folder/'seal.json',dict(name=name,inputs=receipt,parent=parent,code=code,
                                 hashes=hashes,audit=audit,baselines=digest(folder/'baselines.json')))
    print('sealed',name,round(time.monotonic()-start,1),'s',flush=True)


def arguments(cli):
    for key in ('indoor','indoor_run','drives','maze_run','parts','groups','out'):
        cli.add_argument(key,type=Path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument('--scenes',nargs='+',choices=NAMES,default=NAMES)
    cli.add_argument('--workers',type=int,default=4)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    for name in args.scenes:
        predict(args,name)
        gc.collect()
