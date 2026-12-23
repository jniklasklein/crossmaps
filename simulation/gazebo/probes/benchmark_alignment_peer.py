"""Can a single requesting peer independently confirm on received evidence?

Stop each peer at its FIRST promotion. No shared graph, no return-message
credit, no ideal exchange of checks. This is not a two-way consensus test.
"""
import argparse
import json
from pathlib import Path

import cv2

from benchmark_alignment import (APP, Trial, elapsed, ground_truth, judge_radio, load_cutoff,
                                 load_grid, opportunities, read, sha)


def first_promotions(arm, frames, cfg, grid):
    # The sender charged the full native RGB-D packet, intrinsics and local pose.
    # No peer masks, intermediate odometry, shared poses or scene IDs are sent.
    data = {f['id']:f for f in frames}
    local = {}
    first = {}
    for c in sorted(arm['checks'],key=lambda x:x['time_s']):
        a,b = c['source'],c['target']
        peer = data[a]['robot_id']
        if peer in first:
            continue
        if peer not in local:
            local[peer] = Trial(cfg,'global',grid)
        trial = local[peer]
        for k in (a,b):
            if k in trial.keyframes:
                continue
            f = {name:data[k][name] for name in ('id','robot_id','source_id','session_id',
                                                   'stamp_ns','rgb','depth','K','T_local_camera')}
            # Compatible feature space already checked by the summary protocol.
            # A private one-camera submap is sufficient *before* any anchor.
            f.update(feature_space_id='compatible',surfaces=[],submap_id=k)
            trial._cache_features(f)
            trial.robots[f['robot_id']] = f['source_id']
            trial.keyframes[k] = f
            trial.submaps[k] = dict(id=k,source_id=f['source_id'],T_local_submap=f['T_local_camera'],aligned=False)
        candidate = trial._proposal(trial.keyframes[a],trial.keyframes[b],{'wire':1.},'wire')
        if not trial._check_candidate(candidate,'wire'):
            raise ValueError('Duplicate or invalid local check')
        active = [(e['source_frame'],e['target_frame']) for e in trial.constraints.values() if e['active']]
        if active:
            first[peer] = c['time_s'],active
    return first


def evaluate(run,evidence,pairs,radio,out):
    cv2.setNumThreads(1)
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    sweep = read(radio)
    if sweep['identity'] != identity:
        raise ValueError('Wrong radio trace')
    events = [first_promotions(arm,frames,cfg,grid) for arm in sweep['results']]
    gt = ground_truth(run,frames,identity)
    positive,_ = opportunities(frames,grid,gt)
    report = judge_radio(radio,identity,grid,positive)
    report.update(run=run.name,cutoff=identity['cutoff'],checks_sha=sha(pairs),radio_sha=sha(radio))
    report['code'].update({p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('benchmark_alignment.py'),
                           APP/'collab_backend.py')})
    for row,event in zip(report['results'],events):
        row['first_local'] = {peer:dict(time_s=elapsed(t),loops=len(active),
            correct=sum(b in positive.get(a,()) for a,b in active)) for peer,(t,active) in event.items()}
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','evidence','pairs','radio','out'):
        parser.add_argument(name,type=Path)
    evaluate(**vars(parser.parse_args()))
