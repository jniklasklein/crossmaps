"""Post hoc depth-only context diagnostic motivated by the Nov 29 aliases.

Project pooled geometric samples, not segmented objects. A target tile votes
only if two distinct source viewpoints put matter in observed free space.
A single target exposing a broad conflict suffices. All poses are local up to
query receipt, propagated through the candidate. No optimized map or labels.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, read, sha
from benchmark_alignment import grade, error, ground_truth
from collab_context_clearance import clearance
from collab_geometry import depth_points
from maze_context import DRIVES, THIRD, MEASUREMENTS, GAZEBO
from maze_context_history import load, summarize, fingerprints

LIMIT, RADIUS, STEP, TURN = 16, 6., .4, 20.
COLS, ROWS, STRIDE = 16, 9, 24
MARGIN, SUPPORT, MIN_TILES = .35, 2, 18


class Depth:
    def __init__(self,frames):
        self.poses = [f['T_local_camera'] for f in frames]
        self.sources = [f['source_id'] for f in frames]
        self.intrinsics = [f['K'] for f in frames]
        self.nearest = [clearance(f) for f in frames]
        self.clouds = []
        for f,m in zip(frames,self.poses):
            p = depth_points(f['depth'],f['K'],stride=STRIDE)[0]
            self.clouds.append(p @ m[:3,:3].T + m[:3,3])

    def bank(self,anchor,end):
        selected = [anchor]
        for k in range(end,-1,-1):
            if k==anchor or self.sources[k]!=self.sources[anchor]:
                continue
            p = self.poses[k]
            if np.linalg.norm(p[:3,3]-self.poses[anchor][:3,3])>RADIUS:
                continue
            if any(np.linalg.norm(p[:3,3]-self.poses[i][:3,3])<STEP and
                   p[:3,2]@self.poses[i][:3,2]>np.cos(np.deg2rad(TURN)) for i in selected):
                continue
            selected.append(k)
            if len(selected)>=LIMIT:
                break
        return selected

    def project(self,src,dst,relation):
        cloud = np.concatenate([self.clouds[k] for k in src])
        owners = np.repeat(np.arange(len(src)),[len(self.clouds[k]) for k in src])
        scores = []
        for t in dst:
            pose = np.linalg.inv(self.poses[t]) @ relation
            p = cloud @ pose[:3,:3].T + pose[:3,3]
            front = p[:,2]>.15
            p = p[front]
            k = self.intrinsics[t]
            u,v = np.rint(p[:,:2]*[k[0,0],k[1,1]]/p[:,2:]+k[:2,2]).astype(int).T
            near = self.nearest[t]
            h,w = near.shape
            inside = (u>=0)&(u<w)&(v>=0)&(v<h)
            u,v = u[inside],v[inside]
            empty = near[v,u]>p[inside,2]+MARGIN
            cell = (v[empty]*ROWS//h)*COLS + u[empty]*COLS//w
            occupied = np.zeros((len(src),COLS*ROWS),bool)
            occupied[owners[front][inside][empty],cell] = True
            scores.append(int((occupied.sum(axis=0)>=SUPPORT).sum()))
        return max(scores)

    def check(self,q,t,fit):
        a,b = self.bank(q,q),self.bank(t,q)
        relation = self.poses[t] @ fit @ np.linalg.inv(self.poses[q])
        scores = [self.project(a,b,relation),self.project(b,a,np.linalg.inv(relation))]
        return dict(veto=max(scores)>=MIN_TILES,tiles=scores,views=[len(a),len(b)])


def trial(name,pair_dir,majority):
    frames,_,identity,grid = load(name,pair_dir)
    idx = {key:i for i,key in enumerate(identity['order'])}
    start = perf_counter()
    depth = Depth(frames)
    setup = perf_counter()-start
    rows,times = {},[]
    for (q,t),fit in grid.items():
        if fit['ok']:
            start = perf_counter()
            rows[q,t] = depth.check(idx[q],idx[t],fit['T_target_source'])
            times.append(1000*(perf_counter()-start))
    # No oracle or scene decisions until all geometry decisions are frozen.
    run = GAZEBO/'.runtime'/name
    gt = ground_truth(run,frames,identity)
    correct = {(q,t) for q,t in rows if grade(error(grid[q,t]['T_target_source'],np.linalg.inv(gt[t])@gt[q]))}
    prior = read(majority)
    base, = [r for r in prior['runs'] if r['name']==name]
    if (prior['rule']!='majority' or prior['scoring']!=SCORING or
            base['receipt']['truth']!=sha(run/'probe-keyframe-truth.json') or
            base['measurements_sha']!=MEASUREMENTS[name] or
            [(d['pair'],d['correct']) for d in base['diagnostics']]!=
            [([idx[q],idx[t]],(q,t) in correct) for q,t in rows]):
        raise ValueError('Different base decisions or labels')
    diagnostics = []
    for pair,d in zip(rows,base['diagnostics']):
        r = rows[pair]
        r['pair_veto'] = d['evidence']['veto']
        r['abstain'] = False
        diagnostics.append(dict(pair=d['pair'],correct=d['correct'],depth_veto=r['veto'],
                                majority_veto=r['pair_veto'],tiles=r['tiles'],views=r['views']))
    stats = summarize(rows,correct)
    union = summarize({p:dict(d,veto=d['veto'] or d['pair_veto']) for p,d in rows.items()},correct)
    arms = dict(raw=stats['raw'],majority=stats['pair'],depth=stats['history'],union=union['history'])
    print(name,arms,flush=True)
    return dict(name=name,arms=arms,receipt=base['receipt'],measurements_sha=MEASUREMENTS[name],
                setup_s=round(setup,3),fit_ms_p50_p95=np.percentile(times,[50,95]).round(3).tolist(),
                diagnostics=diagnostics)


def run(pair_dir,majority,out):
    if out.exists():
        raise FileExistsError(out)
    paths = [Path(__file__),Path(__file__).with_name('maze_context_history.py'),majority,
             APP/'collab_context_clearance.py',APP/'collab_evaluation.py']
    def hashes():
        return dict(fingerprints(),**{p.name:sha(p) for p in paths})
    before = hashes()
    runs = [trial(name,pair_dir,majority) for name in (THIRD,*DRIVES)]
    if before!=hashes():
        raise ValueError('Input changed during replay')
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=before,scoring=SCORING,runs=runs,
                       indexes='zero-based receipt order; [local query, earlier remote]',
                       tiles='maximum supported tiles from either bank, forward then reverse',
                       policy=dict(limit=LIMIT,radius_m=RADIUS,step_m=STEP,turn_deg=TURN,
                                   tiles=[COLS,ROWS],stride=STRIDE,margin_m=MARGIN,
                                   source_support=SUPPORT,min_tiles=MIN_TILES)),
                  stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair_dir',type=Path)
    parser.add_argument('majority',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))
