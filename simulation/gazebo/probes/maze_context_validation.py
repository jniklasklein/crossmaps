"""Same frozen context checks on a separate recorded maze drive.

Apply the decision to existing native checks only. Isolated two-check
opportunities, not measured rates in an online run. No re-ranking.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, load_cutoff, sha
from benchmark_alignment import grade, error, ground_truth, load_grid
from benchmark_alignment_aliases import episodes
from collab_context_admission import status
from collab_context_history import MajorityHistory
from maze_context import GAZEBO, measurement_sha
from maze_context_depth import Depth
from maze_context_history import decisions, fingerprints, summarize


def arms(rows, depth, correct, active):
    if set(rows)!=set(depth):
        raise ValueError('Different verified cohorts')
    stats = summarize(rows,correct,active)

    def evaluate(block):
        flags = {p:dict(veto=block(p,e),pair_veto=False,abstain=False) for p,e in rows.items()}
        return summarize(flags,correct,active)['history']

    return dict(raw=stats['raw'],pair=stats['pair'],majority=stats['history'],
                conditional=evaluate(lambda p,e:status(e)!='eligible'),
                depth=evaluate(lambda p,e:depth[p]['veto']),
                union=evaluate(lambda p,e:e['veto'] or depth[p]['veto']))


def sources():
    paths = [Path(__file__),Path(__file__).with_name('maze_context_history.py'),
             Path(__file__).with_name('maze_context_depth.py')]
    paths += [APP/('collab_'+k+'.py') for k in ('context_admission','scene_context',
                                                 'context_history','context_clearance','evaluation')]
    return dict(fingerprints(),**{p.name:sha(p) for p in paths})


def replay(grid_path,out):
    if out.exists():
        raise FileExistsError(out)
    frozen = sources()
    name = grid_path.stem
    run = GAZEBO/'.runtime'/name
    evidence = APP/'.runtime/collaboration'/('benchmark-'+name)/'evidence'
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(grid_path,identity,frames)
    if cfg['shadow_mode']:
        raise ValueError('Need automatic confirmation')
    index = {k:i for i,k in enumerate(identity['order'])}
    rows, times = decisions(frames,grid,MajorityHistory)
    depth = Depth(frames)
    audits, dt = {},[]
    for q,t in rows:
        start = perf_counter()
        audits[q,t] = depth.check(index[q],index[t],grid[q,t]['T_target_source'])
        dt.append(1000*(perf_counter()-start))
    active = []
    cases = 0
    for p,r,success,_ in episodes(frames,cfg,grid):
        cases += 1
        if success:
            active.append((p,r))
    # Simulator truth first enters here, after verdicts and native checks.
    gt = ground_truth(run,frames,identity)
    errors = {(q,t):error(grid[q,t]['T_target_source'],np.linalg.inv(gt[t])@gt[q]) for q,t in rows}
    truth = {p for p,delta in errors.items() if grade(delta)}
    report = arms(rows,audits,truth,active)
    if sources()!=frozen:
        raise ValueError('Inputs changed')
    ids = {p:i for i,p in enumerate(rows)}
    checks = [dict(pair=[index[q],index[t]],error_m_deg=errors[q,t],correct=(q,t) in truth,
                   evidence=rows[q,t],depth=audits[q,t]) for q,t in rows]
    result = dict(name=name,scope=__doc__,hashes=frozen,scoring=SCORING,
                  cutoff=identity['cutoff'],truth=sha(run/'probe-keyframe-truth.json'),
                  grid=sha(grid_path),measurements=measurement_sha(grid_path),
                  frames=len(frames),pairs=len(grid),cases=cases,arms=report,checks=checks,
                  promoted_check_indices=[[ids[p],ids[r]] for p,r in active],
                  context_ms_p50_p95=times,
                  depth_ms_p50_p95=np.percentile(dt,[50,95]).round(3).tolist() if dt else [])
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(name,report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid_path',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    replay(**vars(parser.parse_args()))
