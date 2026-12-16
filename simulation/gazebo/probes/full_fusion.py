"""E17 blind combined research arm. No reference or eligibility files.

Keep every E13 gate, refine only a surviving layout, recheck scene context
in the actual request direction. A second consistent view is evidence, not
a solver covariance, active graph factor or statement about the live stack.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import cv2
import numpy as np

from full_blind import CONFIG, MajorityHistory, frames
from full_data import file_hash, write
from paired_objects import read_run
from paired_prepare import ORDER
from benchmark_alignment import Trial
from collab_geometry import pose_delta


def camera_pose(target, source, pose):
    """T_levelTarget_levelSource -> T_opticalTarget_opticalSource."""
    return np.linalg.inv(target['level_camera']) @ pose @ source['level_camera']


def first_support(checks, fits, bank, trial):
    history = []
    for step, pair in enumerate(checks, 1):
        if pair not in fits:
            continue
        q, t = pair
        local = (bank[t]['T_local_camera'] @ fits[pair]
                 @ np.linalg.inv(bank[q]['T_local_camera']))
        for (u,v), prior in history:
            distance, angle = pose_delta(local, prior)
            if (distance <= CONFIG['transform_agreement_translation']
                    and angle <= math.radians(CONFIG['transform_agreement_rotation_deg'])
                    and (trial._distinct_views(bank[u], bank[q])
                         or trial._distinct_views(bank[v], bank[t]))):
                return dict(step=step, pairs=[[u,v],[q,t]])
        history.append((pair, local))
    return None


def accepted(file, runs):
    """Reuse the exact baseline fits and pair order; never use pre-gate candidates."""
    groups = [[c['key'] for c in r['centres']] for r in runs.values()]
    pairs = [(a,b) for left,right in combinations(groups,2) for a in left for b in right]
    with np.load(file, allow_pickle=False) as data:
        if (list(map(tuple,data['keys'].tolist())) != pairs
                or json.loads(data['inputs'].item()) != {k:r['sha256'] for k,r in runs.items()}):
            raise ValueError('Different layout archive')
        fits = data['layout']
        ids = np.flatnonzero(data['layout_n']>0)
        if not np.array_equal(ids, np.flatnonzero(np.isfinite(fits).all(axis=(1,2)))):
            raise ValueError('Inconsistent layout support')
        return {pairs[i]:fits[i] for i in ids}


def route(lane, views, layout, trial):
    query, peer = lane['query'], lane['peer']
    bank = {f['id']:f for f in views[peer]+views[query]}
    options = {tuple(keys) for order in lane['order'].values() for keys in order}
    visual = {tuple(r['keys']):r for r in lane['verified']}
    history = MajorityHistory(list(bank.values()))
    arm = {k:{} for k in ('visual','layout','refined','context')}
    evaluated = []
    for q,t in sorted(options):
        pair = q,t
        if pair in visual:
            row = visual[pair]
            seed = refined = np.asarray(row['camera'])
            arm['visual'][pair] = seed
            source = 'visual'
            test = row
        elif pair in layout:
            seed, refined, source = layout[pair]
            test = history.assess(q,t,refined)
        else:
            continue
        arm['layout'][pair] = seed
        arm['refined'][pair] = refined
        if not test['veto']:
            arm['context'][pair] = refined
        evaluated.append(dict(keys=pair, source=source, seed=seed, refined=refined,
                              veto=bool(test['veto']), extra=int(test['extra'])))
    votes = {}
    for mode, keys in lane['order'].items():
        checks = list(map(tuple, keys))
        votes[mode] = {stage:first_support(checks,fits,bank,trial) for stage,fits in arm.items()}
    return dict(query=query,peer=peer,order=lane['order'],fits=evaluated,support=votes)


def run(job, out):
    from full_dense import Refiner
    cv2.setNumThreads(1)
    root, reports = job/'data', job/'results'
    paths = [reports/'blind.json',reports/'layout.npz']
    hashes = {p.name:file_hash(p) for p in paths}
    blind = json.loads(paths[0].read_bytes())
    runs = {n:read_run(root,n) for n in ORDER}
    if blind['inputs'] != {n:r['sha256'] for n,r in runs.items()}:
        raise ValueError('Different semantic inputs')
    centres = {c['key']:c for r in runs.values() for c in r['centres']}
    proposals = accepted(paths[1], runs)
    refiner = Refiner(job/'raw',root)
    layout, rows = {}, []
    for i, ((a,b), seed) in enumerate(proposals.items(),1):
        fit, info = refiner.refine(a,b,seed)
        source = 'dense' if fit is not None else 'layout'
        pose = seed if fit is None else fit
        rows.append(dict(keys=[a,b],dense=fit,info=info))
        raw, updated = (camera_pose(centres[a],centres[b],m) for m in (seed,pose))
        layout[b,a] = (raw, updated, source)
        layout[a,b] = (np.linalg.inv(raw),np.linalg.inv(updated),source)
        if i%20 == 0 or i == len(proposals):
            print(i, '/', len(proposals), 'accepted proposals tested', flush=True)
    views = frames(root,job/'surveys',False)
    trial = Trial(CONFIG,'global',{})
    for bank in views.values():
        for f in bank:
            trial._cache_features(f)
    lanes = [route(lane,views,layout,trial) for lane in blind['links']]
    write(out,dict(hashes=hashes,layout=rows,links=lanes))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('out',type=Path)
    run(**vars(cli.parse_args()))
