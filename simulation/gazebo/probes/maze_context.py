"""Paired transfer of the frozen Annex scene veto to two Nov 30 maze cutoffs.

Run with PAIR_DIR containing <run>.jsonl from alignment_pairs.py, and a fresh
output path. This tests geometric fits and verifiable query coverage, NOT
ranked retrieval, link scheduling, pose-graph updates or online consensus.
A separate diagnostic regrades previously identified possible bad two-check
promotions; these correlated pairs are not a measured live failure rate.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, load_cutoff, read, sha
from annex_score import surfaces
from benchmark_alignment import grade, ground_truth, load_grid, error
from collab_material_evidence import contradiction

GAZEBO = Path(__file__).resolve().parents[1]
PILOT = GAZEBO/'baselines/object-guided-witness-20261215'
DRIVES = ('20261130-133838-55392', '20261130-132824-53854')
THIRD = '20261129-135930-25713'
# The original grids fingerprint *every* collab module in their first line.
# Regenerating after adding a module changes that header. Only tolerate that
# difference: bind the input hashes, matcher, settings and all pair rows.
MEASUREMENTS = {
    DRIVES[0]:'0ab8fda6a165968850f195fbce6385194d1c68c23e9b5e51d6ec6e786c3b3f85',
    DRIVES[1]:'7621b4affe7e56255557d1dcf33702e3383a5dbd1034b11277b3b706884b0105',
    THIRD:'bceaf0b50cf006cd655e7c9b54f42f8100736cacafaef827f3ae31ae490ba046',
}
POLICIES = ('material', 'node_veto', 'veto', 'material_or_veto')


def measurement_sha(path):
    header, rows = path.read_bytes().split(b'\n',1)
    meta = json.loads(header)
    del meta['baseline']
    return hashlib.sha256(json.dumps(meta,sort_keys=True).encode()+b'\n'+rows).hexdigest()


def local_view(frame):
    # Reuse Annex structural exclusions and anonymous ID / shape checks.
    # No final graph state, position, sequence, session, labels or scene IDs.
    packet = {f's{i}_{field}':row.get(field) for i,row in enumerate(frame['surfaces'])
              for field in ('points_camera','dino','clip')}
    return dict(rgb=frame['rgb'], depth=frame['depth'], K=frame['K'],
                feature_space_id=frame['feature_space_id'],
                surfaces=surfaces(frame,packet,frame['robot_id'],0))


def decisions(frames, grid, assess):
    views = {f['id']:local_view(f) for f in frames}
    rows = {}
    elapsed = []
    for (a,b),fit in grid.items():
        if not fit['ok']:
            continue
        src, dst = views[a], views[b]
        T = fit['T_target_source'].copy()
        start = perf_counter()
        verdict = assess(src,dst,T)
        elapsed.append(1000*(perf_counter()-start))
        if not all(isinstance(verdict[k], (bool,np.bool_)) for k in ('node_veto','veto')):
            raise ValueError('Missing boolean context decision')
        if not np.array_equal(T,fit['T_target_source']):
            raise ValueError('Post-fit gate altered verification')
        # Native material predicate takes the target first.
        color = bool(contradiction(dst,src,T))
        rows[a,b] = dict(material=color, node_veto=bool(verdict['node_veto']),
                         veto=bool(verdict['veto']), material_or_veto=color or bool(verdict['veto']),
                         evidence={k:int(verdict[k]) for k in ('tested','conflicts','free','appearance')
                                   if k in verdict})
    return rows, np.percentile(elapsed,[50,95]).round(3).tolist() if elapsed else []


def summarize(decided, correct, episodes=None):
    true = set(correct)
    false = decided.keys() - true
    if not true.issubset(decided) or any(set(pair)-false or len(set(pair))!=2 for pair in episodes or ()):
        raise ValueError('Scored cohort inconsistent with passing fits or known aliases')
    def queries(pairs):
        return {q for q,_ in pairs}
    t, f = queries(true), queries(false)
    arms = {}
    for mode in POLICIES:
        denied = {pair for pair,d in decided.items() if d[mode]}
        arms[mode] = dict(removed_correct=len(true & denied), blocked_false=len(false & denied),
                          remaining_true_queries=len(queries(true-denied)),
                          lost_true_queries=len(t-queries(true-denied)),
                          remaining_false_queries=len(queries(false-denied)),
                          blocked_bad_episodes=(sum(bool(denied.intersection(pair)) for pair in episodes)
                                                if episodes is not None else None))
    return dict(verified=len(decided), correct=len(true), incorrect=len(false),
                true_queries=len(t), false_queries=len(f),
                bad_episodes=len(episodes) if episodes is not None else None, arms=arms)


def episodes(alias_report, name, receipt, ids):
    trial, = [r for r in alias_report['runs'] if r['run']==name]
    if (alias_report['scoring']!=SCORING or trial['grid_sha']!=receipt['grid']
            or trial['truth_sha']!=receipt['truth'] or trial['cutoff']!=receipt['cutoff']):
        raise ValueError('Unrelated alias receipt')
    pairs = [tuple((ids[q],ids[t]) for q,t in example['indexes'])
             for example in trial['aliases'] if example['group']=='both_wrong']
    if len(pairs) != trial['groups']['both_wrong']['promoted']:
        raise ValueError('Incomplete prior alias ledger')
    return pairs


def evaluate(name, pair_dir, assess):
    run = GAZEBO/'.runtime'/name
    evidence = APP/'.runtime/collaboration'/('benchmark-'+name)/'evidence'
    pairs = pair_dir/(name+'.jsonl')
    frames,_,identity = load_cutoff(run,evidence)
    # Check complete frame hashes, order, verifier, recipe and pair membership.
    grid = load_grid(pairs,identity,frames)
    grid_sha = sha(pairs)
    if measurement_sha(pairs)!=MEASUREMENTS[name]:
        raise ValueError('Different frozen inputs, matcher or measurements')
    decided, times = decisions(frames,grid,assess)
    # Only now load the original labels and measured margins.
    gt = ground_truth(run,frames,identity)
    saved = read(PILOT/(name+'.json'))
    receipt = saved['receipt']
    if (saved['name']!=name or receipt['cutoff']!=identity['cutoff']
            or receipt['truth']!=sha(run/'probe-keyframe-truth.json')):
        raise ValueError('Different frozen cutoff or labels')
    correct = {p for p in decided
               if grade(error(grid[p]['T_target_source'],np.linalg.inv(gt[p[1]]) @ gt[p[0]]))}
    ids = identity['order']
    bad = episodes(read(PILOT/'alias-risk.json'),name,receipt,ids) if name in DRIVES else None
    summary = summarize(decided,correct,bad)
    if {k:saved['cohort'][k] for k in ('queries','pairs','verified','correct','verifiable')} != dict(
            queries=len(frames),pairs=len(grid),verified=len(decided),correct=len(correct),
            verifiable=summary['true_queries']):
        raise ValueError('Prior geometric baseline did not reproduce')
    changed = [dict(pair=[ids.index(k) for k in p],correct=p in correct,evidence=d['evidence'],
                    vetoes=[k for k in POLICIES[:3] if d[k]])
               for p,d in decided.items() if any(d[k] for k in POLICIES)]
    diagnostics = {}
    for label,subset in [('correct',correct),('incorrect',decided.keys()-correct)]:
        rows = [decided[p]['evidence'] for p in subset]
        diagnostics[label] = dict(under_three_tested=sum(r['tested'] < 3 for r in rows),
                                  any_conflict=sum(r['conflicts'] > 0 for r in rows),
                                  any_empty=sum(r['free'] > 0 for r in rows),
                                  any_appearance=sum(r['appearance'] > 0 for r in rows))
    return dict(name=name,receipt=receipt,actual_grid_sha=grid_sha,measurements_sha=MEASUREMENTS[name],
                frames=len(frames),pairs=len(grid),
                verification=identity['matcher'],summary=summary,context_ms_p50_p95=times,
                diagnostics=diagnostics,changed=changed)


def run(pair_dir,out,third=False):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    names = (THIRD,) if third else DRIVES
    paths = [Path(__file__),PILOT/'alias-risk.json']+[PILOT/(n+'.json') for n in names]
    paths += [Path(__file__).with_name(k+'.py') for k in
              ('alignment_pairs','benchmark_alignment','annex_score','export_retained_maze')]
    paths += [APP/('collab_'+k+'.py') for k in ('material_evidence','scene_context','evaluation')]
    before = {p.name:sha(p) for p in paths}
    from collab_scene_context import assess
    drives = [evaluate(name,pair_dir,assess) for name in names]
    if before!={p.name:sha(p) for p in paths}:
        raise ValueError('Code or reference changed during run')
    for drive in drives:
        print(drive['name'],drive['summary'])
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=before,scoring=SCORING,
                       indexes='zero-based receipt order; [local,remote]',
                       runs=drives),stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair_dir',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--third',action='store_true',help='Nov 29 route only; no prior alias ledger')
    run(**vars(parser.parse_args()))
