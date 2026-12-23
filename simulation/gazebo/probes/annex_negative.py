"""Annex disjoint-library control. All A views are in an absent room.

Measure every arm's first two choices before judging; all passing fits are
false. Replay each pair of local coordinate blocks in its own empty native
backend, in query then rank order. Never mix gauges, use the other peer's
checks or count a single fit as confirmation. Also replay all isolated
two-fit subsets as counterfactual risks, not observed failure rates.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from annex_score import APP, VERIFY, cohorts, error, geometry, load, rank, receipt, sha, worker_settings
from benchmark_alignment_peer import first_promotions

CONFIG = dict(shadow_mode=False, verifications_per_keyframe=2, min_visual_inliers=12,
              min_overlap=.25, max_registration_rmse=.065,
              corroboration_translation=.12, corroboration_rotation_deg=6.,
              transform_agreement_translation=.18, transform_agreement_rotation_deg=7.)


def libraries(peers, labels):
    target = {'similar_8','varied_8','combined'}
    for name, frames in cohorts(peers, labels):
        if name in target:
            yield name, [f for f in frames if labels[f['id']]['kind']!='reference']


def audit(jobs, data, grid):
    groups = defaultdict(list)
    for position, (q,t) in enumerate(jobs,1):
        groups[data[q]['block'],data[t]['block']].append((position,q,t))
    events, isolated = [], []
    pairs = 0

    def first(rows):
        frames = {key:data[key] for _,q,t in rows for key in (q,t)}
        checks = [dict(time_s=i,source=q,target=t) for i,q,t in rows]
        return first_promotions(dict(checks=checks),list(frames.values()),CONFIG,grid).get('rover_a')

    for rows in groups.values():
        event = first(rows)
        if event:
            position, active = event
            if len(active)<2 or not all(grid[p]['ok'] for p in active):
                raise ValueError('Invalid native promotion')
            events.append(dict(at_check=position,active=active))
        fits = [row for row in rows if grid[row[1],row[2]]['ok']]
        for pair in combinations(fits,2):
            pairs += 1
            event = first(pair)
            if event:
                isolated.append(event[1])
    passed = [(q,t) for q,t in jobs if grid[q,t]['ok']]
    return dict(checks=len(jobs),false_fits=len(passed),false_fit_queries=len({q for q,t in passed}),
                checked_blocks=len(groups),promoted_blocks=len(events),first_promotions=events,
                isolated_two_fit_tests=pairs,isolated_promotions=len(isolated),
                isolated_active=isolated)


def provenance(inputs,features,truth):
    result = receipt(inputs,features,truth)
    files = [Path(__file__),Path(__file__).with_name('annex_score.py'),
             Path(__file__).with_name('benchmark_alignment_peer.py'),
             APP/'collab_backend.py',APP/'collab_provisional.py',APP/'collab_retrieval.py']
    result['code'].update({p.name:sha(p) for p in files})
    return result


def run(inputs,features,truth,out,workers=4):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    frozen = provenance(inputs,features,truth)
    queries,peers,labels = load(inputs,features,truth)
    data = {x['id']:x for x in queries+peers}
    gauges = defaultdict(set)
    for key,frame in data.items():
        gauges[frame['robot_id'],frame['block']].add(labels[key]['room'])
    if any(len(rooms)!=1 for rooms in gauges.values()):
        raise ValueError('Multiple physical rooms in one coordinate block')

    rows, pairs = [],set()
    for name,bank in libraries(peers,labels):
        if len(bank)!=(64 if name=='combined' else 32):
            raise ValueError('Require four poses per distractor room')
        arms = rank(queries,bank)
        for arm in arms.values():
            arm['top2'] = {q:ts[:2] for q,ts in arm.pop('ranks').items()}
            pairs.update((q,t) for q,targets in arm['top2'].items() for t in targets)
        rows.append(dict(name=name,peer_views=len(bank),arms=arms))
    if len(rows)!=3 or any(labels[q]['room']==labels[t]['room'] for q,t in pairs):
        raise ValueError('Need three disjoint libraries')
    print('Verifying',len(pairs),'distinct pairs',flush=True)

    def verify(pair):
        q,t = pair
        return pair,geometry.verify_rgbd(data[q],data[t],**VERIFY)

    with worker_settings(len(data)), ThreadPoolExecutor(max_workers=workers) as pool:
        grid = dict(pool.map(verify,sorted(pairs)))
    errors = []
    for (q,t),fit in grid.items():
        if fit['ok']:
            expected = np.linalg.inv(labels[t]['T_world_camera']) @ labels[q]['T_world_camera']
            errors.append(dict(q=q,t=t,error_m_deg=list(error(fit['T_target_source'],expected))))
    for row in rows:
        for mode,arm in row['arms'].items():
            jobs = [(f['id'],t) for f in queries for t in arm['top2'][f['id']]]
            arm.update(audit(jobs,data,grid))
            print(row['name'],mode,arm['checks'],arm['false_fits'],arm['promoted_blocks'],
                  arm['isolated_promotions'],arm['isolated_two_fit_tests'],flush=True)
    if frozen!=provenance(inputs,features,truth):
        raise ValueError('Inputs or code changed')
    report = dict(scope=__doc__,receipt=frozen,config=CONFIG,verifier=VERIFY,
                  queries=len(queries),opencv=cv2.__version__,numpy=np.__version__,
                  unique_checks=len(grid),unique_false_fits=len(errors),wrong_fit_errors=errors,
                  results=rows)
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','features','truth','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))
