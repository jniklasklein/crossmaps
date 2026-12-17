"""E27. Paired, label-blind chronological replay of the five fixed policies.

Run this process without any evaluation labels. Ranking never sees pair
measurements. The judge lives in a separate process (scene_score27).
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np

import collab_scene_pipeline as pipe
import collab_geometry as geometry
import collab_visual_matches as features
from collab_object_retrieval import _decode
from scene_backend27 import solve


def dump(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    import collab_object_retrieval, collab_scene_context, collab_retrieval_exchange, collab_pnp
    here = Path(__file__).parent
    files = [Path(m.__file__) for m in (pipe, geometry, features, collab_pnp,
             collab_object_retrieval, collab_scene_context, collab_retrieval_exchange)]
    files += [here/name for name in ('scene_replay27.py', 'scene_backend27.py',
              'graph_cycle20.py', 'graph_trajectory21.py', 'benchmark_alignment.py',
              'graph_stream25.py', 'full_fusion.py')]
    return {f.name:digest(f) for f in files}


def schedule(frames):
    plans = {}
    for mode in dict.fromkeys(p.rank for p in pipe.ARMS.values()):
        plan = pipe.rankings(frames, mode)
        plans[mode] = plan
        # Independently discard the suffix. Include tied receipt batches.
        for q in (1, 2, 3):
            end = frames[len(frames)*q//4]['arrival_s']
            part = [f for f in frames if f['arrival_s'] <= end]
            earlier, sizes = pipe.rankings(part, mode)
            if (earlier != {k:v for k,v in plan[0].items() if k[0] in sizes}
                    or sizes != {k:plan[1][k] for k in sizes}):
                raise ValueError('Suffix-dependent shortlist')
    return plans


def describe(frames):
    tracks = Counter()
    coverage = Counter()
    for f in frames:
        owner = f['robot_id']
        patches = _decode(pipe.encode(f, 'objects'))[3]
        current = {(owner,p.track) for p in patches}
        coverage['frames'] += 1
        coverage['with_objects'] += int(bool(current))
        coverage['with_history'] += int(any(tracks[k] for k in current))
        coverage['with_entity_history'] += int(any(tracks[k] and k[1].startswith('e:') for k in current))
        coverage['with_edges'] += int(len(current)>=2)
        tracks.update(current)
    return dict(coverage, tracks=len(tracks), repeated=sum(n>1 for n in tracks.values()),
                repeated_entities=sum(n>1 and k[1].startswith('e:') for k,n in tracks.items()))


def measure(frames, plans, grid, workers):
    pairs = list(dict.fromkeys((q,t) for orders,_ in plans.values()
                               for (q,_),keys in orders.items() for t in keys))
    data = {f['id']:f for f in frames}
    # One physical snapshot per key. A cached response is logically private to
    # a directed lane: each subscriber is charged its own copy on first use.
    def prepare(k):
        f = data[k]
        packets = pipe.pack(f)
        sizes = pipe.sizes_and_audit(f, packets)
        return k, (sizes, pipe.unpack(packets[0]), packets)
    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        inventory = dict(pool.map(prepare, sorted({t for _,t in pairs})))
        print('scheduled',len(pairs),'pairs',len(inventory),'targets',flush=True)
        checks = {}
        # Re-evaluate every positive and a regular sample of failed cached
        # pairs over delivered grayscale. Compute every uncached pair.
        def fit(pair):
            q,t = pair
            row = geometry.verify_rgbd(data[q],inventory[t][1],**pipe.VERIFY)
            return np.asarray(row['T_target_source']) if row['ok'] else None
        jobs = []
        grid = grid or {}
        for i,k in enumerate(pairs):
            old = grid.get(k)
            if old is None or old['ok'] or i%100==0:
                jobs.append(k)
            else:
                checks[k] = None
        print('native checks',len(jobs),'including',sum(k not in grid for k in jobs),'new',flush=True)
        limit = features._CACHE_LIMIT
        features._CACHE_LIMIT = 4*len(frames)
        try:
            for i,(pair,T) in enumerate(zip(jobs,pool.map(fit,jobs),strict=True)):
                if pair in grid:
                    old = grid[pair]
                    if bool(old['ok']) != (T is not None) or (T is not None and
                            not np.allclose(old['T_target_source'],T,rtol=0,atol=1e-8)):
                        raise ValueError('Changed native geometry: '+str(pair))
                checks[pair] = T
                if i%250==249:
                    print('fit',i+1,len(jobs),round(time.monotonic()-start,1),flush=True)
        finally:
            features._CACHE_LIMIT = limit
            features._CACHE.clear()
    return checks, inventory, dict(pairs=len(pairs), evaluated=len(jobs),
                                   uncached=sum(k not in grid for k in jobs))


def replay(frames, policy, plan, inventory, checks):
    data = {f['id']:f for f in frames}
    owners = sorted({f['robot_id'] for f in frames})
    lanes = {(a,b):pipe.Lane() for a in owners for b in owners if a != b}
    orders, sizes = plan
    for k,size in sizes.items():
        for subscriber in owners:
            if subscriber != data[k]['robot_id']:
                lanes[subscriber,data[k]['robot_id']].charge_summary(k,size)
    fits, accepted, queries = [], [], []
    def verify(query, peer):
        T = checks[query['id'],peer['id']]
        return dict(ok=T is not None, T_target_source=T)
    for (q,peer), targets in orders.items():
        queries.append([q,peer,targets])
        lane = lanes[data[q]['robot_id'],peer]
        for t in targets:
            lengths, mono, packets = inventory[t]
            def receive(kind):
                if (t,kind) not in lane.seen:
                    raise ValueError('Unpaid data')
                return mono if kind == 'geometry' else pipe.unpack(*packets)
            row = pipe.compare(policy,lane,data[q],t,lengths,receive,verify)
            if row:
                fits.append(row)
                if not (row['context'] and row['context']['veto']):
                    accepted.append((q,t,np.asarray(row['T'])))
    bill = sum((x.payload for x in lanes.values()),Counter())
    return dict(queries=queries, fits=fits, wire=dict(bill), bytes=sum(bill.values()),
                rows=[(q,t,T.tolist()) for q,t,T in accepted], **solve(frames,accepted))


def run(name, bank, out, workers):
    if name == 'outdoor':
        import scene_outdoor27 as adapter
    else:
        import scene_maze27 as adapter
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    code = sources()
    frames,grid,receipt = adapter.load(name, bank)
    if receipt['matcher'] != pipe.VERIFY:
        raise ValueError('Different verifier configuration')
    info = describe(frames)
    print(name,info,flush=True)
    plans = schedule(frames)
    checks, inventory, audit = measure(frames, plans, grid, workers)
    hashes, result = {}, {}
    for key,policy in pipe.ARMS.items():
        r = replay(frames,policy,plans[policy.rank],inventory,checks)
        result[key] = r
        dest = out/(key+'.json')
        dump(dest,r)
        hashes[key] = digest(dest)
        print(key, len(r['fits']),len(r['rows']),len(r['proofs']),r['bytes'],flush=True)
    if result['C']['queries'] != result['D']['queries']:
        raise ValueError('Scene veto changed search')
    if any(v!=result['E'][k] for k,v in result['D'].items() if k not in ('wire','bytes')):
        raise ValueError('Evidence staging changed decisions')
    if sources() != code:
        raise ValueError('Code changed during prediction')
    dump(out/'seal.json',dict(name=name,inputs=receipt, observations=info, audit=audit,
                              hashes=hashes, code=code, adapter=digest(Path(adapter.__file__))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('bank',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))
