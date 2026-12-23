"""Counterfactual arrival orders and a separate, fixed material-veto audit.

Only reorders complete streams, never individual shots within one robot. No
verification feedback, recency bonus, graph update or transport in this test.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import (APP, Trial, all_pairs, error, grade, ground_truth,
                                 hits, load_cutoff, load_grid, sha)
from collab_material_evidence import contradiction


def shifted(frames, robot, seconds):
    rows = [dict(f, arrival_s=f['arrival_s'] + (seconds if f['robot_id']==robot else 0))
            for f in frames]
    rows.sort(key=lambda f:(f['arrival_s'], f['robot_id'], f['id']))
    return rows


def labels(frames, grid, gt, veto=False):
    eligible = {}
    verified = good = blocked = lost = 0
    for q,t in all_pairs(frames):
        a,b = q['id'],t['id']
        direct = (a,b) in grid
        check = grid[a,b] if direct else grid[b,a]
        if not check['ok']:
            continue
        pose = check['T_target_source']
        if not direct:
            pose = np.linalg.inv(pose)
        verified += 1
        correct = grade(error(pose,np.linalg.inv(gt[b]) @ gt[a]))
        if correct:
            good += 1
            eligible.setdefault(a,set()).add(b)
        if veto and contradiction(t,q,pose):
            blocked += 1
            lost += int(correct)
    return eligible,dict(correct=good, rejected_correct=lost, wrong=verified-good, rejected_wrong=blocked-lost)


def rank_only(frames, cfg, modes):
    backend = Trial(cfg,'content',{})
    result = {name:{} for name in modes}
    for frame in frames:
        f = backend._validated(frame)
        backend.keyframes[f['id']] = f
        backend.robots[f['robot_id']] = f['source_id']
        for name in modes:
            rows = backend.alignment_policy.rank(backend,f,name)
            result[name][f['id']] = [row[0] for row in rows]
    return result


def compare(ranks, eligible):
    arm_hits = {k:{q for q,correct in eligible.items() if correct.intersection(rows[q][:2])}
                for k,rows in ranks.items()}
    content = arm_hits['content']
    return {k:dict(hits=hits(rows,eligible), gained_vs_content=len(arm_hits[k]-content),
                   lost_vs_content=len(content-arm_hits[k])) for k,rows in ranks.items()}


def run_offsets(run,evidence,pairs,out):
    cv2.setNumThreads(1)
    frames,cfg,identity = load_cutoff(run,evidence)
    gt = ground_truth(run,frames,identity)
    grid = load_grid(pairs,identity,frames)
    scenarios = [(None,0)] + [(robot,s) for s in (120,600)
                               for robot in sorted({f['robot_id'] for f in frames})]
    report = dict(run=run.name, cutoff=identity['cutoff'], checks_sha=sha(pairs),
                  code={p.name:sha(p) for p in (Path(__file__),APP/'collab_material_evidence.py',
                      APP/'collab_alignment_policy.py',APP/'collab_object_retrieval.py')}, results=[])
    for robot,delay in scenarios:
        rows = shifted(frames,robot,delay)
        ranks = rank_only(rows,cfg,('global','content','segments','objects','graph','hybrid'))
        eligible,counts = labels(rows,grid,gt,veto=not delay)
        if not delay:
            report['veto_audit'] = counts
        result = compare(ranks,eligible)
        report['results'].append(dict(delayed=robot,seconds=delay,queries=len(eligible),arms=result))
        print(robot,delay,len(eligible),[v['hits']['2'] for v in result.values()],flush=True)
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','evidence','pairs','out'):
        parser.add_argument(name,type=Path)
    run_offsets(**vars(parser.parse_args()))
