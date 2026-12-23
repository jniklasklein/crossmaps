"""Counterfactual aliases, not an observed risk or confirmation-rate estimate.

For each requester, enumerate all unordered pairs of distinct verified checks
against earlier remote views. Consider a fresh unaligned requester with only
those checks; apply native first-promotion gates before joining ground truth.
If the two measurements share the same remote image, also test the reverse
local witness ranking with each measurement as seed. In either direction the
available local prefix ends at the later query. No actual fetches are assumed.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import APP, SCORING, Trial, error, grade, ground_truth, load_cutoff, load_grid, sha
from benchmark_alignment_peer import first_promotions
from collab_geometry import pose_delta
from collab_material_evidence import contradiction
from collab_witness_search import rank_witnesses


def episodes(frames, cfg, grid):
    data = {f['id']:f for f in frames}
    idx = {key:i for i,key in enumerate(data)}
    trial = Trial(cfg,'global',grid)
    for f in frames:
        trial._cache_features(f)
    relation = {(q,t):data[t]['T_local_camera'] @ v['T_target_source']
                 @ np.linalg.inv(data[q]['T_local_camera'])
                for (q,t),v in grid.items() if v['ok']}

    def distinct(a,b):
        return trial._distinct_views(data[a],data[b])

    def rank(seed, target, second):
        # No success filter on the candidate bank. Test exactly the candidate
        # being proposed, using all distinct chronological choices, not truth.
        end = max(idx[seed],idx[second])
        pool = [f for f in frames[idx[target]+1:end+1]
                if f['robot_id'] == data[seed]['robot_id'] and distinct(seed,f['id'])]
        ranked = rank_witnesses(data[target], pool, np.linalg.inv(relation[seed,target]))
        return next((i for i,(f,_) in enumerate(ranked,1) if f['id']==second),None)

    for p,r in combinations(relation,2):
        a,b = p
        c,d = r
        requester = data[a]['robot_id']
        if requester != data[c]['robot_id']:
            continue
        active = False
        ranks = None
        # Cheap necessary conditions from _corroborate. Always run the real
        # cold-start confirmation logic for survivors, not just this filter.
        delta,angle = pose_delta(relation[p],relation[r])
        if (delta <= cfg['transform_agreement_translation']
                and angle <= math.radians(cfg['transform_agreement_rotation_deg'])
                and (distinct(a,c) or distinct(b,d))):
            checks = [dict(source=q,target=t,time_s=data[q]['arrival_s']) for q,t in (p,r)]
            result = first_promotions(dict(checks=checks),frames,cfg,grid)
            active = requester in result and set(result[requester][1]) == {p,r}
            if active and b == d:
                ranks = [rank(a,b,c),rank(c,d,a)]
        yield p,r,active,ranks


def evaluate(run, evidence, pairs):
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    if cfg['shadow_mode']:
        raise ValueError('Require automatic confirmation')
    cases = list(episodes(frames,cfg,grid))
    gt = ground_truth(run,frames,identity)
    data = {f['id']:f for f in frames}
    idx = {key:i for i,key in enumerate(data)}
    errors = {(q,t):error(v['T_target_source'],np.linalg.inv(gt[t]) @ gt[q])
              for (q,t),v in grid.items() if v['ok']}
    veto = {(q,t):contradiction(data[t],data[q],grid[q,t]['T_target_source'])
            for q,t in errors}

    groups = {name:dict(episodes=0, same_remote=0, promoted=0, promoted_after_veto=0,
                        promoted_same_remote=0, ranked_either=0, top1_either=0,
                        top1_earlier_seed=0, top1_later_seed=0)
              for name in ('both_wrong','mixed','both_correct')}
    examples = []
    for p,r,active,ranks in cases:
        tag = ('both_wrong','mixed','both_correct')[int(grade(errors[p]))+int(grade(errors[r]))]
        row = groups[tag]
        row['episodes'] += 1
        row['same_remote'] += int(p[1]==r[1])
        if not active:
            continue
        row['promoted'] += 1
        row['promoted_after_veto'] += int(not (veto[p] or veto[r]))
        if ranks:
            row['promoted_same_remote'] += 1
            row['ranked_either'] += int(any(ranks))
            row['top1_either'] += int(1 in ranks)
            row['top1_earlier_seed'] += int(ranks[0]==1)
            row['top1_later_seed'] += int(ranks[1]==1)
        if tag != 'both_correct':
            examples.append(dict(group=tag, indexes=[[idx[q],idx[t]] for q,t in (p,r)],
                                 errors_m_deg=[errors[p],errors[r]], ranks=ranks))
    return dict(run=run.name,cutoff=identity['cutoff'],grid_sha=sha(pairs),
                truth_sha=sha(run/'probe-keyframe-truth.json'), verified=len(errors),
                wrong=sum(not grade(v) for v in errors.values()), cases=len(cases),
                groups=groups, aliases=examples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--drive',nargs=3,type=Path,action='append',required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    files = [Path(__file__),Path(__file__).with_name('benchmark_alignment.py'),
             Path(__file__).with_name('benchmark_alignment_peer.py'),
             APP/'collab_backend.py',APP/'collab_witness_search.py',APP/'collab_material_evidence.py']
    code = {p.name:sha(p) for p in files}
    runs = [evaluate(*drive) for drive in args.drive]
    if code != {p.name:sha(p) for p in files}:
        raise ValueError('Source changed during diagnostic')
    with args.out.open('x') as out:
        json.dump(dict(code=code,scoring=SCORING,runs=runs,
                       scope='Isolated cold starts; correlated, no radio, not an observed rate',
                       indexes='zero-based receipt order; [local,remote] pairs',
                       ranks='earlier seed, later seed; pool through later query; null = not ranked'),
                  out,indent=2,allow_nan=False)
