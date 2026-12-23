"""Paired first-promotion experiments. Peer decisions freeze before label access."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import (APP, Trial, elapsed, error, grade, ground_truth,
    load_cutoff, load_grid, opportunities, sha)
from collab_retrieval_exchange import replay_exchange
from collab_second_view import LocalChecks

RATES = (80000,90000,100000,110000,120000)
POLICIES = ('reciprocal','adjacent','reuse','witness')


def digest():
    app = ('collab_second_view','collab_witness_search','collab_backend',
           'collab_object_retrieval','collab_retrieval_exchange','collab_geometry')
    files = [APP/(k+'.py') for k in app]
    files += [Path(__file__).with_name(k+'.py') for k in
              ('alignment_pairs','benchmark_alignment','benchmark_alignment_second_view','alignment_studio')]
    return {p.name:sha(p) for p in files}


def run_trials(frames,cfg,grid,rates=RATES,modes=('compact','global'),policies=POLICIES):
    results = []
    end = frames[-1]['arrival_s'] + 10.
    for rate in rates:
        for mode in modes:
            for policy in policies:
                arm = replay_exchange(frames,mode,bps=rate,byte_cap=5_000_000,deadline_s=end,
                      budget=2,admission=policy,check_factory=lambda:LocalChecks(Trial(cfg,'global',grid)))
                results.append(arm)
        print('Finished',rate,'bps',flush=True)
    return results


def validate(arm,frames):
    data = {x['id']:x for x in frames}
    submitted = [(q['source'],t) for q in arm['queries'] for t in q['targets']]
    if (arm['wire_bytes']>arm['byte_cap'] or arm['wire_bytes']!=sum(arm['bytes_by_kind'].values())
            or arm['wire_bytes']!=sum(arm['bytes_by_sender'].values())
            or [q['source'] for q in arm['queries']]!=list(data)
            or len(set(submitted))!=arm['scheduled'] or len(submitted)!=arm['scheduled']
            or any(len(q['targets'])>arm['budget'] for q in arm['queries'])
            or len(arm['checks'])+arm['missing_checks']!=arm['scheduled']):
        raise ValueError('Budget, wire or cohort mismatch')
    unused = set(submitted)
    done = {}
    for c in arm['checks']:
        a,b = c['source'],c['target']
        if (data[a]['source_id']==data[b]['source_id'] or (a,b) not in unused
                or not max(data[a]['arrival_s'],data[b]['arrival_s'])<=c['time_s']<=arm['deadline_s']):
            raise ValueError('Missing, duplicate, early or late check')
        done[a,b] = c['time_s']
        unused.remove((a,b))
    for peer,(s,active) in arm['first_local'].items():
        if len(active)<2 or any(data[a]['source_id']!=peer or done[a,b]>s for a,b in active):
            raise ValueError('Unpaid confirmation')


def judge(arm,frames,grid,gt):
    validate(arm,frames)
    robots = {f['source_id']:f['robot_id'] for f in frames}
    hits,chronological = set(),set()
    passed = {}
    reverse = 0
    for c in arm['checks']:
        a,b = c['source'],c['target']
        direct = (a,b) in grid
        check = grid[(a,b) if direct else (b,a)]
        reverse += int(not direct)
        if check['ok']:
            estimate = check['T_target_source']
            correct = grade(error(estimate if direct else np.linalg.inv(estimate),np.linalg.inv(gt[b]) @ gt[a]))
            passed[a,b] = correct
            if correct:
                hits.add(a)
                if direct:
                    chronological.add(a)
    events = {robots[source]:dict(at_s=elapsed(s),loops=len(active),
              all_correct=all(passed[p] for p in active),
              unique_remote=len({p[1] for p in active}),unique_local=len({p[0] for p in active}))
              for source,(s,active) in arm['first_local'].items()}
    actions = Counter(j['action'] for j in arm['witness_jobs'])
    return dict(bps=arm['bps'],mode=arm['mode'],policy=arm['admission'],peers=events,
         bytes=arm['wire_bytes'],evidence_bytes=arm['bytes_by_kind'].get('evidence',0),
         fetched=arm['delivered'].get('evidence',0),scheduled=arm['scheduled'],checks=len(arm['checks']),
         verified=len(passed),correct=sum(passed.values()),forward_hits=len(chronological),
         reverse_checks=reverse,any_order_hits=len(hits),reuse=actions['reuse'],requests=actions['fetch'])


def save(path,data):
    with path.open('x') as out:
        json.dump(data,out,allow_nan=False,indent=2)
        out.write('\n')


def report(name,frames,cfg,grid,gt,arms,receipt,code):
    if digest()!=code:
        raise ValueError('Source changed during experiment')
    _,cohort = opportunities(frames,grid,gt)
    return dict(name=name,code=code,receipt=receipt,cohort=cohort,verification=cfg,
                deadline_s=arms[0]['deadline_s'],byte_cap=arms[0]['byte_cap'],budget=arms[0]['budget'],
                results=[judge(a,frames,grid,gt) for a in arms])


def maze(run,evidence,pairs,out):
    code = digest()
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    arms = run_trials(frames,cfg,grid)
    gt = ground_truth(run,frames,identity)
    receipt = dict(grid=sha(pairs),cutoff=identity['cutoff'],truth=sha(run/'probe-keyframe-truth.json'))
    save(out,report(run.name,frames,cfg,grid,gt,arms,receipt,code))


def studio(case,out):
    from alignment_studio import fixture,captures
    code = digest()
    frames,cfg,grid,gt = fixture(case)
    h = hashlib.sha256()
    for f in frames:
        for field in ('rgb','depth','K','T_local_camera','global_descriptor'):
            h.update(f[field].tobytes())
    receipt = dict(inputs=h.hexdigest(),features='pixel-hsv-grad-v1')
    arms = run_trials(frames,cfg,grid)
    results = [report(case,frames,cfg,grid,gt,arms,receipt,code)]
    # Identical sensor stream, physically separate replica. Do not run
    # a different scheduler or let the evaluator pick which events count.
    if case=='studio':
        _,replica = captures('alias')
        results.append(report('alias',frames,cfg,grid,replica,arms,receipt,code))
    save(out,results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='scene',required=True)
    recorded = sub.add_parser('maze')
    for name in ('run','evidence','pairs','out'):
        recorded.add_argument(name,type=Path)
    for name in ('studio','moved'):
        sub.add_parser(name).add_argument('out',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.scene=='maze':
        maze(args.run,args.evidence,args.pairs,args.out)
    else:
        studio(args.scene,args.out)
