"""E14: recheck the selected two-agent E13 pose, within that contact's packet."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from collab_material_evidence import tile_offsets
from dense_fit import INDOOR, points, refine, transform
from mv_audit import routes
from mv_objects import encode, decode
from mv_replay import cases, cache_key, decide, ev, score, E12
from mv_verify import adaptive, rank, REPLY


def contradict(a,b,T):
    out = []
    for x,y,pose in ((a,b,T),(b,a,np.linalg.inv(T))):
        offsets = tile_offsets(x,y,pose)
        vals = [v for i,v in offsets]
        conflicts = 0
        if len(vals)>=12:
            delta = np.asarray(vals)-np.median(vals,axis=0)
            conflicts = int((np.linalg.norm(delta,axis=1)>.48).sum())
        out.append(dict(tiles=len(vals),conflicts=conflicts))
    return out


def challenge(checks, photo):
    """Local hue disagreement is only a veto with poor multi-view support."""
    local = any(c['conflicts']>=2 for c in checks)
    return dict(veto=local,photo=photo,combined=bool(local and photo<.85))


def cloud(submap):
    a,b = submap.frames
    return np.vstack([transform(points(a,far=8.),submap.step),points(b,far=8.)])


def revisit(maps,row):
    """Recover only the actual packet(s) admitted by the frozen byte scheduler."""
    ix = row['picks']['tracked']
    if ix is None:
        return None
    selected = row['records'][ix]
    left,right = selected['ids']
    received = {}
    sent = 0
    for sub in sorted(maps[0],key=rank,reverse=True):
        payload = encode(sub)
        if sent+4+len(payload)+REPLY<=row['cap']:
            sent += 4+len(payload)
            decoded = decode(payload)
            received[tuple(f['id'] for f in decoded.frames)] = decoded
    if row['bytes']!=sent+REPLY:
        raise ValueError('Different wire cost')
    a = received[tuple(left)]
    b = next(s for s in maps[1] if [f['id'] for f in s.frames]==right)
    seed = np.array(selected['T'])
    fit = refine(cloud(a),cloud(b),seed,INDOOR)
    T = fit['T'] if fit['ok'] else seed
    checks = contradict(a.frames[-1],b.frames[-1],T)
    return dict(ids=selected['ids'],seed=seed,T=T,fit=fit,checks=checks,
                **challenge(checks,selected['photo']))


def trials(group,folder):
    if group=='alias':
        from dense_alias import cases as aliases
        yield from aliases(folder)
    elif group=='moving':
        from dense_twins import cases as moving
        for key,views,cap,ref in moving(folder):
            yield key,views,cap,lambda ref=ref:ref
    else:
        control = json.loads((E12/'twins.json').read_bytes())['cases']
        for batch in (cases('twins',folder,None),routes(folder,True)):
            for name,views,truth in batch:
                yield name,views,control[name]['results']['first']['bytes'],truth

def run(group,folder,out):
    if out.exists():
        raise FileExistsError(out)
    cache,results = {},{}
    for key,views,cap,truth in trials(group,folder):
        sides = [[v for v in views if v['robot_id']==r] for r in sorted(set(v['robot_id'] for v in views))]
        ids = tuple(cache_key(f) for f in sides)
        with ev.worker_settings(len(views)):
            for digest,frames in zip(ids,sides):
                if digest not in cache:
                    cache[digest] = adaptive(frames)
            maps,policies = zip(*(cache[d] for d in ids))
            pair = ids,cap
            if pair not in cache:
                row = decide(*maps,cap)
                cache[pair] = dict(bytes=row['bytes'],cap=cap,inputs=ids,policies=policies,
                                   local=row['local'],candidate=revisit(maps,row))
            result = deepcopy(cache[pair])
        c = result['candidate']
        if c:
            ref = truth()
            for field in ('seed','T'):
                pick = dict(ids=c['ids'],T=c[field])
                score(dict(records=[pick]),ref)
                if group=='moving':
                    from dense_twins import lower_bound
                    pick['minimum_error_m'] = lower_bound(ref,[a[-1] for a in c['ids']],pick['T'])
                result[field] = {k:v for k,v in pick.items() if k not in ('ids','T')}
        results[key] = result
        print(key,result.get('T'),c and c['veto'],flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['alias','moving','twins'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))
