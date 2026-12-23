"""Causal multi-view transfer on frozen maze checker fits, not ranked retrieval.

Decide once at each query using only available history; no retrospective
reconsideration. A previously possible isolated two-fit promotion survives
only if both checks survive. These correlated opportunities are neither a
live rate nor a model of witness scheduling or network bandwidth.

  python maze_context_history.py PAIR_DIR LEDGER.json --freeze-ledger
  python maze_context_history.py PAIR_DIR RESULTS.json --ledger LEDGER.json
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, load_cutoff, read, sha
from benchmark_alignment import grade, ground_truth, load_grid, error
from benchmark_alignment_aliases import episodes
from collab_backend import plain
from maze_context import (DRIVES, THIRD, MEASUREMENTS, PILOT, GAZEBO, local_view,
                          measurement_sha, episodes as prior_aliases)

# Native cold starts, computed before inspecting the treatment results. Bind
# even the 2,000 correct promotions (the prior report only lists bad ones).
LEDGER_SHA = '2a81c567d6c6b77cd25bbb9474c651fc740c4fd5ab8424e9393e035a06a492fd'


def fingerprints():
    paths = [Path(__file__).with_name(k+'.py') for k in (
        'alignment_pairs','benchmark_alignment','benchmark_alignment_peer',
        'benchmark_alignment_aliases','maze_context')]
    paths += [APP/('collab_'+k+'.py') for k in (
        'geometry','backend','alignment_policy','witness_search')]
    return {p.name:sha(p) for p in paths}


def load(name, pair_dir):
    run = GAZEBO/'.runtime'/name
    evidence = APP/'.runtime/collaboration'/('benchmark-'+name)/'evidence'
    pairs = pair_dir/(name+'.jsonl')
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    if cfg['shadow_mode'] or measurement_sha(pairs)!=MEASUREMENTS[name]:
        raise ValueError('Different frozen inputs, matcher or measurements')
    return frames,cfg,identity,grid


def promoted(name, pair_dir):
    frames,cfg,identity,grid = load(name,pair_dir)
    idx = {key:i for i,key in enumerate(identity['order'])}
    active = []
    cases = 0
    for p,r,success,_ in episodes(frames,cfg,grid):
        cases += 1
        if success:
            active.append([[idx[a],idx[b]] for a,b in (p,r)])
    print(name,cases,'possible episodes;',len(active),'promotable',flush=True)
    return dict(measurements=MEASUREMENTS[name],cases=cases,promoted=active)


def freeze(pair_dir,out):
    if out.exists():
        raise FileExistsError(out)
    before = fingerprints()
    drives = {name:promoted(name,pair_dir) for name in DRIVES}
    if before!=fingerprints():
        raise ValueError('Promotion code changed while freezing')
    with out.open('x') as stream:
        json.dump(dict(code=before,drives=drives),stream,sort_keys=True,allow_nan=False)


def decisions(frames, grid, history_type):
    views = [dict(local_view(f),id=f['id'],robot_id=f['robot_id'],source_id=f['source_id'],
                  T_local_camera=f['T_local_camera']) for f in frames]
    archive = history_type(views)
    rows = {}
    elapsed = []
    for pair,fit in grid.items():
        if not fit['ok']:
            continue
        pose = fit['T_target_source'].copy()
        start = perf_counter()
        row = plain(archive.assess(*pair,pose))
        elapsed.append(1000*(perf_counter()-start))
        if not all(isinstance(row.get(k),bool) for k in ('veto','abstain','pair_veto')):
            raise ValueError('Missing boolean decision')
        if not np.array_equal(pose,fit['T_target_source']):
            raise ValueError('History guard changed the measurement')
        rows[pair] = row
    return rows, np.percentile(elapsed,[50,95]).round(3).tolist() if elapsed else []


def summarize(rows, correct, active=None):
    def queries(pairs):
        return {q for q,_ in pairs}

    def count(kept):
        true, false = kept & correct, kept - correct
        promotions = None
        if active is not None:
            promotions = dict(both_correct=0,both_wrong=0,mixed=0)
            for p,r in active:
                if p in kept and r in kept:
                    tag = ('both_wrong','mixed','both_correct')[int(p in true)+int(r in true)]
                    promotions[tag] += 1
        return dict(correct=len(true),incorrect=len(false),
                    removed_correct=len(correct)-len(true),
                    blocked_false=len(rows)-len(correct)-len(false),
                    true_queries=len(queries(true)),false_queries=len(queries(false)),
                    lost_true_queries=len(queries(correct)-queries(true)),promotions=promotions)

    if not correct.issubset(rows) or any(p==r or p not in rows or r not in rows for p,r in active or ()):
        raise ValueError('Cohort inconsistent with passing fits')
    return dict(raw=count(set(rows)),
                pair=count({p for p,d in rows.items() if not d['pair_veto']}),
                history=count({p for p,d in rows.items() if not d['veto']}),
                history_strict=count({p for p,d in rows.items() if not (d['veto'] or d['abstain'])}))


def evaluate(name, pair_dir, ledger, history_type):
    frames,_,identity,grid = load(name,pair_dir)
    rows, times = decisions(frames,grid,history_type)
    # Freeze all decisions before reading any labels or joining promotions.
    run = GAZEBO/'.runtime'/name
    gt = ground_truth(run,frames,identity)
    saved = read(PILOT/(name+'.json'))
    receipt = saved['receipt']
    if (saved['name']!=name or receipt['cutoff']!=identity['cutoff']
            or receipt['truth']!=sha(run/'probe-keyframe-truth.json')):
        raise ValueError('Different frozen cutoff or labels')
    errors = {(q,t):error(grid[q,t]['T_target_source'],np.linalg.inv(gt[t]) @ gt[q])
              for q,t in rows}
    correct = {p for p,d in errors.items() if grade(d)}
    ids = identity['order']
    active = None
    if name in DRIVES:
        entry = ledger[name]
        active = [tuple((ids[q],ids[t]) for q,t in case) for case in entry['promoted']]
    arms = summarize(rows,correct,active)
    cohort = dict(queries=len(frames),pairs=len(grid),verified=len(rows),
                  correct=len(correct),verifiable=arms['raw']['true_queries'])
    if any(saved['cohort'][k]!=v for k,v in cohort.items()):
        raise ValueError('Prior geometric baseline did not reproduce')
    if active is not None:
        prior = read(PILOT/'alias-risk.json')
        bad = prior_aliases(prior,name,receipt,ids)
        trial, = [r for r in prior['runs'] if r['run']==name]
        if (entry['measurements']!=MEASUREMENTS[name] or entry['cases']!=trial['cases']
                or arms['raw']['promotions']!={k:v['promoted'] for k,v in trial['groups'].items()}
                or [pair for pair in active if correct.isdisjoint(pair)]!=bad):
            raise ValueError('Prior promotion ledger did not reproduce')

    diagnostics = [dict(pair=[ids.index(k) for k in p],correct=p in correct,
                        error_m_deg=errors[p],evidence=row) for p,row in rows.items()]
    return dict(name=name,receipt=receipt,measurements_sha=MEASUREMENTS[name],
                actual_grid_sha=sha(pair_dir/(name+'.jsonl')),cohort=cohort,arms=arms,
                isolated_cases=ledger[name]['cases'] if active is not None else None,
                context_ms_p50_p95=times,diagnostics=diagnostics)


def run(pair_dir,out,ledger,rule='exact'):
    if out.exists():
        raise FileExistsError(out)
    if sha(ledger)!=LEDGER_SHA:
        raise ValueError('Unrelated or modified promotion ledger')
    cache = read(ledger)
    if cache['code']!=fingerprints():
        raise ValueError('Promotion code changed since freeze')
    paths = [Path(__file__),PILOT/'alias-risk.json',ledger]
    paths += [PILOT/(name+'.json') for name in (*DRIVES,THIRD)]
    paths += [Path(__file__).with_name(k+'.py') for k in ('annex_score','export_retained_maze')]
    paths += [APP/('collab_'+k+'.py') for k in ('evaluation','scene_context','context_history')]
    if rule=='clearance':
        paths.append(APP/'collab_context_clearance.py')
    def hashes():
        return dict(fingerprints(),**{p.name:sha(p) for p in paths})
    before = hashes()
    if rule=='clearance':
        from collab_context_clearance import History
    elif rule=='majority':
        from collab_context_history import MajorityHistory as History
    else:
        from collab_context_history import History
    runs = []
    for name in (*DRIVES,THIRD):
        trial = evaluate(name,pair_dir,cache['drives'],History)
        print(name,trial['arms'],flush=True)
        runs.append(trial)
    if hashes()!=before:
        raise ValueError('Source or references changed during replay')
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=before,scoring=SCORING,rule=rule,
                       indexes='zero-based receipt order; [local query, earlier remote]',
                       history_strict='withhold on veto or abstention',
                       separate_route_without_promotions=THIRD,runs=runs),
                  stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair_dir',type=Path)
    parser.add_argument('out',type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ledger',type=Path)
    parser.add_argument('--rule',choices=('exact','clearance','majority'),default='exact')
    mode.add_argument('--freeze-ledger',action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.freeze_ledger:
        freeze(args.pair_dir,args.out)
    else:
        run(args.pair_dir,args.out,args.ledger,args.rule)
