"""E32 blind replay. Only within-capture surface ownership may change.

The exchange, registration, layout score, veto, deferral and solver are the
frozen E31 implementation. Repack for each stage: aliases can change the
compressed context length, hence also the affordable camera set.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import time

import cv2

import collab_consolidation32 as con
import correspondence_replay31 as prior
from scene_replay27 import digest, dump

STAGES = {'D':'T', 'F':'L', 'O':'H'}
PAIRS = {'J':'K', **STAGES}
ARMS = tuple(PAIRS) + tuple(PAIRS.values())
NAMES = prior.NAMES


def sources():
    files = [Path(con.__file__), Path(__file__)]
    return {**prior.sources(), **{p.name:digest(p) for p in files}}


def read(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError('Changed sealed file: '+str(path))
    return json.loads(data)


def load(args, name, images):
    frames, meta, receipt, parent, controls = prior.load(args, name, images)
    folder = args.parts/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != prior.sources() or seal['parent'] != parent
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(prior.ARMS)):
        raise ValueError('Different E31 control: '+name)
    preds = {a:read(folder/(a+'.json'), seal['hashes'][a]) for a in ('J','K')}
    prior.checks._validate(frames, dict(controls, G=preds['J'], S=preds['K']))
    return frames, meta, receipt, sha256(body).hexdigest(), controls, preds


def relabel(frame, tree, stage):
    """Fail closed if anything except entity_id was replaced or reordered."""
    out = con.apply(frame, tree, stage)
    def same(a, b, skip):
        return a.keys()-{skip} == b.keys()-{skip} and all(
            a[k] is b[k] for k in a if k != skip)
    if (not same(out, frame, 'surfaces') or
            not all(same(a,b,'entity_id') for a,b in
                    zip(frame['surfaces'],out['surfaces'],strict=True))):
        raise ValueError('Consolidation changed source observations')
    return out


def image_order(frames):
    """A read-only shadow for the inspector. Never a source of nominations."""
    index = {}
    for _, batch in groupby(frames, key=lambda x:x['arrival_s']):
        batch = list(batch)
        for f in batch:
            index.setdefault(f['robot_id'],prior.old._GlobalIndex()).add(f)
        for f in batch:
            x,q = f['robot_id'],f['id']
            for y in sorted(index.keys()-{x}):
                yield q, y, [t for t,_ in index[x].rank(q,index[y],'global')]


def baseline(frames, order, pred):
    """Recover the no-layout runner-up for each paid second choice.

    A substitution can only be between complete cache hits; it cannot change
    any wire charge or the subsequent cache. Do not equate paid order to slot.
    """
    owner = {f['id']:f['robot_id'] for f in frames}
    fits = {(f['q'],f['t']) for f in pred['fits']}
    lanes, rows = {}, []
    for (q,y,images), (k,r,paid) in zip(order, pred['queries'], strict=True):
        if (q,y) != (k,r):
            raise ValueError('Different release order')
        wallet = lanes.setdefault((owner[q],y), prior.old.replay.protocol.Wallet(True))
        choices = prior.old.cache.select(images, wallet)
        targets = []
        for t in paid:
            slot = int(t != images[0])
            orig = choices[slot]
            if t != orig and not {(orig,'context'), (t,'context')} <= wallet.seen:
                raise ValueError('A changed runner-up was not fully paid')
            targets.append(orig)
            wallet.seen.add((t,'geometry'))
            if (q,t) in fits:
                wallet.seen.add((t,'context'))
        rows.append([q,y,targets])
    return rows


def replay(frames, pool, memo):
    service = prior.old.Service(frames, memo, pool)
    records = prior.schedule(frames, service, pool)
    preds = {a:records[a].result(frames) for a in ('J','K')}
    if any(w.remaining < 0 for a in preds for w in records[a].lanes.values()):
        raise ValueError('Exhausted credit')
    return preds['J'], preds['K'], dict(service.audit,pairs=len(service.fits))


def predict(args, name):
    start = time.monotonic()
    code = sources()
    frames, meta, receipt, parent, controls, results = load(args,name,True)
    memo = prior.measurements(dict(controls, **results))
    if name in prior.maze.maze.MAZE:
        memo = {k:(v['T_target_source'].tolist() if v['ok'] else None) for k,v in meta.items()}
    print(name, len(frames), 'frames', flush=True)
    order = list(image_order(frames))
    baselines = {'J':baseline(frames,order,results['J'])}
    if baselines['J'] != controls['CL']['queries']:
        raise ValueError('Cache shadow does not reproduce E30')
    # No temporal state: group exclusively within each capture, once. Never
    # hand the entire frame inventory, peer data or labels to the grouper.
    then = time.monotonic()
    trees = {f['id']: con.analyze(f) for f in frames}
    print(name,'grouping s',round(time.monotonic()-then,3),flush=True)
    audit = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for a,b in STAGES.items():
            batch = [relabel(f,trees[f['id']],a) for f in frames]
            results[a],results[b],audit[a] = replay(batch,pool,memo)
            if name in prior.maze.maze.MAZE and audit[a].get('new',0):
                raise ValueError('Camera pair outside E27 grid')
            baselines[a] = baseline(frames,order,results[a])
            gc.collect()
            print(name,a,b,results[a]['bytes'],'bytes',round(time.monotonic()-start,1),'s',flush=True)
    if code != sources():
        raise ValueError('Changed code during replay')
    folder = args.out/name
    folder.mkdir(exist_ok=False)
    hashes = {}
    for arm in ARMS:
        path = folder/(arm+'.json')
        dump(path,results[arm])
        hashes[arm] = digest(path)
    dump(folder/'trees.json',trees)
    dump(folder/'baselines.json',baselines)
    dump(folder/'seal.json',dict(name=name,inputs=receipt,parent=parent,code=code,
                                 hashes=hashes,audit=audit,trees=digest(folder/'trees.json'),
                                 baselines=digest(folder/'baselines.json')))
    print('sealed', name, round(time.monotonic()-start,1), 's',flush=True)


def arguments(cli):
    for key in ('indoor','indoor_run','drives','maze_run','parts','out'):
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
