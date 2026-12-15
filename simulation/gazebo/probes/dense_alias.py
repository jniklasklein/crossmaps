"""E14: counterfactual duplicate locations on the six moving Aria contacts.

Not a new recording or a physically rendered scene. Hold proposal features and
3D parts fixed. Perturb receiver RGB only, then recompute local and cross-camera
fits. The matcher never sees a reference offset or which scenes are duplicates.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from mv_replay import E12, cache_key, cases as original, ev, score
from mv_verify import adaptive, decide

KINDS = ('positive', 'clone', 'stripe')


def band(frame):
    """Local horizontal stripe at 1.10–1.55 m, without GT or inter-map pose."""
    T, K, z = (frame[k] for k in ('T_local_camera', 'K', 'depth'))
    y,x = np.ogrid[:z.shape[0], :z.shape[1]]
    height = T[2,3] + z*(T[2,0]*(x-K[0,2])/K[0,0] +
                         T[2,1]*(y-K[1,2])/K[1,1] + T[2,2])
    return (z>.2) & (z<=8.) & (height>=1.10) & (height<=1.55)


def stripe(frame):
    mask = band(frame)
    bgr = frame['rgb'].copy()
    bgr[mask] = np.rint(.55*bgr[mask] + .45*np.array([25.,65.,240.])).astype(np.uint8)
    return dict(frame, rgb=bgr)


def offset(ref, receiver):
    """Translate only the receiver's scoring poses into a second room."""
    result = dict(ref)
    for key in receiver:
        if ref[key] is not None:
            T = ev.rigid(ref[key]).copy()
            T[0,3] += 9.
            result[key] = T.tolist()
    return result


def cases(folder, kinds=KINDS):
    """Yield the exact E13 order and small cap; truth() for scoring only."""
    controls = json.loads((E12/'aria.json').read_bytes())['cases']
    if not set(kinds)<=set(KINDS):
        raise ValueError('Unknown alias treatment')
    for name,views,truth in original('aria',Path(folder),None):
        control = controls[name]
        if control['order'] != [v['id'] for v in views]:
            raise ValueError('Different exposure schedule')
        cap = control['results']['first']['bytes']
        _, second = sorted({v['robot_id'] for v in views})
        ids = frozenset(f['id'] for f in views if f['robot_id']==second)
        def duplicate(truth=truth, ids=ids):
            return offset(truth(),ids)
        for kind in kinds:
            images = views if kind!='stripe' else [
                stripe(v) if v['robot_id']==second else v for v in views]
            yield name+'-'+kind, images, cap, truth if kind=='positive' else duplicate


def baseline(folder, out):
    if out.exists():
        raise FileExistsError(out)
    results = {}
    cache = {}
    for name,views,cap,truth in cases(folder):
        streams = [[v for v in views if v['robot_id']==r]
                   for r in sorted({v['robot_id'] for v in views})]
        with ev.worker_settings(len(views)):
            keys = tuple(cache_key(f) for f in streams)
            for key,frames in zip(keys, streams):
                if key not in cache:
                    cache[key] = adaptive(frames)
            maps,policies = zip(*(cache[k] for k in keys))
            # Only identical inputs and identical budgets may share a decision.
            if (keys,cap) != cache.get('previous'):
                frozen = decide(*maps,cap)
                cache['previous'] = keys,cap
            row = deepcopy(frozen)
        score(row,truth())
        row['policies'] = list(policies)
        row['input_sha256'] = keys
        if name.endswith('-stripe'):
            row['mean_band_fraction'] = float(np.mean([band(f).mean() for f in streams[1]]))
        results[name] = row
        print(name,row['bytes'],{a:row['records'][i]['outcome'] if i is not None else '-'
                                  for a,i in row['picks'].items()},flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    baseline(**vars(parser.parse_args()))
