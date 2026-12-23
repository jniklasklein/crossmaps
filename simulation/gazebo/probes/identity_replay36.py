"""E36 · offline identity inference from the frozen E34 purchases.

Final component poses and both local feature archives are available here.
They were not available to the online selector. Reconstruct the original
pre-fit assignments; the identity layer computes additional post-fit witnesses
separately. No reference labels, fixed-camera audit or new camera purchases.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gc
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

import assignment_replay34 as prior
import collab_assignment34 as matcher
import collab_consolidation32 as groups
import inspect_landmark_views as views
import inspect_proposals as search
from scene_replay27 import digest, dump


NAMES = prior.NAMES
ARMS = tuple(a for pair in prior.METHODS.items() for a in pair)
# SHA-256 of the sorted {scene:E34 prediction seal digest} JSON. The
# inference process never opens the score or label files to obtain this.
BASE = 'b380fed54595a4c73a5586a84ed71b211eb9e0cda6331ee957513f4fc01075b8'


def sources():
    import collab_identity36 as model
    files = [Path(m.__file__) for m in (model,views,search)] + [Path(__file__)]
    return {**prior.sources(), **{p.name:digest(p) for p in files}}


def parents(args):
    seals = {n:digest(args.assignment/n/'seal.json') for n in NAMES}
    if sha256(json.dumps(seals,sort_keys=True).encode()).hexdigest() != BASE:
        raise ValueError('Different E34 recording inventory')
    return seals


def _array(values, shape):
    arr = np.asarray(values)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError('Invalid recorded measurement')
    arr.flags.writeable = False
    return arr


def _vector(archive,key,width):
    value = archive.get(key)
    if value is None or not value.size:
        return None
    vec = _array(value,(width,))
    return vec if np.linalg.norm(vec)>0 else None


def observation(frame,tree):
    """Full source-local measurements, not reduced viewer cloud samples."""
    parts = {}
    with views._bound(*frame.features) as archive:
        meta = json.loads(archive['metadata'].item())
        if (meta['id'],meta['robot_id']) != (frame['id'],frame['robot']):
            raise ValueError('Wrong feature capture')
        owners = tree['owners']
        aux = set(tree['aux'])
        for i,surface in enumerate(meta['surfaces']):
            k = str(surface['local_id'])
            if k in parts or owners['J'][k] != surface.get('entity_id'):
                raise ValueError('Different E32 capture ownership')
            points = archive[f's{i}_points_camera']
            parts[k] = dict(id=k,owner=owners['O'][k],raw_owner=owners['J'][k],
                            aux=k in aux,quality=surface['quality'],
                            recognition_only=surface.get('recognition_only',False),
                            points=_array(points,(len(points),3)),
                            dino=_vector(archive,f's{i}_dino',384),
                            clip=_vector(archive,f's{i}_clip',512))
    if parts.keys() != owners['O'].keys() or parts.keys() != owners['J'].keys():
        raise ValueError('Different local part inventory')
    return dict(id=frame['id'],robot=frame['robot'],time=frame['time'],
                local=_array(frame['local'],(4,4)),parts=parts,
                session=meta['session_id'],feature_space=meta['feature_space_id'])


def placed(frames,pred):
    """Camera → final component. Separate components never share a gauge."""
    components = pred['components']
    labels = {r:i for i,group in enumerate(components) for r in group}
    if (len(labels) != sum(map(len,components)) or set(labels) != {f['robot'] for f in frames.values()}
            or frames.keys() != pred['poses'].keys()):
        raise ValueError('Different E34 camera or component inventory')
    return {k:dict(f,component=labels[f['robot']],pose=_array(pred['poses'][k],(4,4)))
            for k,f in frames.items()}


def load(args,name):
    """Bind the E34 → E33 → E32 chain without running the native verifier."""
    parent = parents(args)[name]
    read = prior.groups.read
    a,b,c = (root/name for root in (args.assignment,args.independent,args.groups))
    seal = read(a/'seal.json',parent)
    ctrl = read(b/'seal.json',seal['parent'])
    local = read(c/'seal.json',ctrl['parent'])
    if (seal['code'] != prior.sources() or any(
            item['name'] != name or item['inputs'] != seal['inputs'] for item in (seal,ctrl,local))
            or seal['controls'] != {k:ctrl['hashes'][k] for k in prior.CONTROLS}):
        raise ValueError('Mismatched controls or code')
    trees = read(c/'trees.json',local['trees'])
    shadow = read(b/'baselines.json',ctrl['baselines'])['N']
    if read(a/'baselines.json',seal['baselines']) != dict.fromkeys(prior.PAIRS,shadow):
        raise ValueError('Unmatched E34 cache shadow')
    preds = {arm:read(folder/(arm+'.json'),h) for folder,hashes in
             ((a,seal['hashes']),(b,seal['controls'])) for arm,h in hashes.items()}
    frames = views.load_scene(name,args.indoor,views.sim.RUNTIME,receipt=seal['inputs'])
    data = {f['id']:observation(f,trees[f['id']]) for f in frames}
    if (set(trees) != data.keys() or len({f['feature_space'] for f in data.values()}) != 1
            or len({(f['robot'],f['session']) for f in data.values()}) != len({f['robot'] for f in data.values()})):
        raise ValueError('Incompatible recording sessions or feature spaces')
    return dict(parent=parent,inputs=seal['inputs'],data=data,frames=frames,trees=trees,
                preds=preds,shadow=shadow)


def _assignments(record,method):
    """Recover only actual layout votes on this method's selected cameras.

    The E34 seal logs camera choices, fits and proof rows, not their layout
    assignments. Reconstruct the latter at the original PRE-fit placement.
    """
    pred = record['preds']
    first,second = pred[method],pred[prior.METHODS[method]]
    plan = search.Proposals(record['frames'],dict(G=first,S=second,CL=dict(queries=record['shadow'])))
    views_by_key = {f['id']:f for f in record['frames']}

    @lru_cache(8)
    def local(q):
        frame = groups.apply(search._raw(views_by_key[q]),record['trees'][q],'O')
        return matcher.query(frame).objects

    @lru_cache(64)
    def compact(t):
        # Source handles are joined back for bookkeeping, never used to
        # match. Only the same peer rows that reached E34's scorer survive.
        view = search._view(views_by_key[t])
        owners = record['trees'][t]['owners']['O']
        for patch in view['surfaces']:
            owner = owners[patch['local_id']]
            if owner is not None:
                patch['entity_id'] = 'entity:'+str(owner)
        return matcher.describe(view).objects

    ranked = {}
    for q,_,paid in first['queries']:
        for t in paid:
            row = plan.trace(q,t)
            if row['reason'] != 'ranked':
                continue
            T = np.linalg.inv(views_by_key[t]['local']) @ (row['placement'] @ views_by_key[q]['local'])
            a,b = local(q),compact(t)
            report = matcher.correspond(a,b,T,method)
            ranked[q,t] = [dict(a=str(a.parts[p.i]['local_id']),b=str(b.parts[p.j]['local_id']),
                                vote=p.vote,affinity=p.affinity) for p in report.pairs]
    return ranked


def events(pred,ranked):
    """Preserve failed checks, deferrals and proof timing; no success labels."""
    earlier,now = {},set()
    for proof in pred['proofs']:
        i,j = proof['earlier'],proof['now']
        if not 0 <= i < j < len(pred['rows']):
            raise ValueError('Invalid proof references')
        key = tuple(pred['rows'][i][:2])
        earlier[key] = min(j,earlier.get(key,j))
        now.add(tuple(pred['rows'][j][:2]))
    fits = {(f['q'],f['t']):f for f in pred['fits']}
    log = []
    seen = {}
    for q,peer,paid in pred['queries']:
        for t in paid:
            key = q,t
            if key in seen:
                raise ValueError('Repeated camera check')
            seen[key] = len(log)+1
            fit = fits.get(key)
            if fit is None:
                state = 'failed'
            elif fit['context'].get('deferred'):
                state = 'deferred'
            elif fit['context']['veto']:
                state = 'rejected'
            else:
                state = 'confirmed' if key in now else 'later' if key in earlier else 'alone'
            if (key in now or key in earlier) and state not in ('confirmed','later'):
                raise ValueError('Proof uses an unavailable measurement')
            log.append(dict(check=len(log)+1,q=q,t=t,peer=peer,state=state,ranked=key in ranked,
                            pairs=ranked.get(key,[]),T=_array(fit['T'],(4,4)) if fit else None))
    if not (now | earlier.keys() | fits.keys() | ranked.keys()) <= seen.keys():
        raise ValueError('Unpaid evidence')
    for event in log:
        event['available'] = event['check']
        if event['state']=='later':
            j = earlier[event['q'],event['t']]
            other = tuple(pred['rows'][j][:2])
            event['available'] = max(event['check'],seen[other])
    return log


def trials(record,arms=ARMS):
    for method,deferred in prior.METHODS.items():
        if method not in arms and deferred not in arms:
            continue
        ranked = _assignments(record,method)
        for arm in (method,deferred):
            if arm not in arms:
                continue
            pred = record['preds'][arm]
            frames = placed(record['data'],pred)
            log = events(pred,ranked)
            for e in log:
                a,b = frames[e['q']],frames[e['t']]
                if (a['robot']==b['robot'] or b['robot']!=e['peer'] or a['time']<b['time']
                        or (e['state'] in ('confirmed','later') and a['component']!=b['component'])):
                    raise ValueError('Incompatible paid check')
                for p in e['pairs']:
                    if a['parts'][p['a']]['aux'] or b['parts'][p['b']]['aux']:
                        raise ValueError('Auxiliary mask supplied a vote')
            yield arm,frames,log


def predict(args,name):
    from collab_identity36 import infer
    cv2.setNumThreads(1)
    code = sources()
    record = load(args,name)
    results = {}
    for arm,frames,log in trials(record,args.arms):
        result = infer(frames,log)
        if not {'entities','seeded','stats'} <= result.keys():
            raise ValueError('Incomplete identity result')
        results[arm] = result
        print(name,arm,len(log),'checks',len(result['entities']),'entities',flush=True)
    if code != sources() or parents(args)[name] != record['parent']:
        raise ValueError('Inputs changed during replay')
    folder = args.output/name
    folder.mkdir(exist_ok=False)
    hashes = {}
    for arm,result in results.items():
        path = folder/(arm+'.json')
        dump(path,result)
        hashes[arm] = digest(path)
    dump(folder/'seal.json',dict(name=name,code=code,parent=record['parent'],
                                 inputs=record['inputs'],hashes=hashes))
    gc.collect()


def arguments(cli):
    for key in ('indoor','groups','independent','assignment','output'):
        cli.add_argument(key,type=Path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    arguments(cli)
    cli.add_argument('--scenes',nargs='+',choices=NAMES,default=NAMES)
    cli.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS,
                     help='Subsets are for diagnostics only. Scoring requires all arms.')
    cli.add_argument('--workers',type=int,default=4)
    args = cli.parse_args()
    if args.workers==1:
        for name in args.scenes:
            predict(args,name)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(predict,args,n) for n in args.scenes]
            for job in jobs:
                job.result()
