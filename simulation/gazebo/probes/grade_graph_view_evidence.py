"""Replay recent-patch inspection on all retained whole-maze exposures. GT after prediction only."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from preassign_shared import clip_order, load_capture
from collab_backend import identifier
from collab_view_evidence import MAX_PRIORS, MAX_AGE_NS, patch_evidence


def oracle(old, cur, points, source_gt, target_gt, stride):
    """Vote on single-pixel rays using independent simulator poses, not the estimated pose.

    Only named source-instance points with support in the frozen source raster
    and a gradeable current GT surface enter object-specific agreement.
    """
    a,b=source_gt['T_world_camera'],target_gt['T_world_camera']
    T=np.linalg.solve(b,a)
    chosen={}; names=Counter()
    def project(p,k,shape):
        if not np.isfinite(p).all() or p[2]<=.1:return None
        x,y=np.rint((k@p)[:2]/p[2]).astype(int)
        if 0<=x<shape[1] and 0<=y<shape[0]:return int(x),int(y)
    for p in points:
        cell=project(p,old['K'],old['depth'].shape)
        if cell is None:continue
        x,y=cell
        if not np.isclose(p[2],old['depth'][y,x],rtol=.009,atol=.025):continue
        label=int(source_gt['labels'][y//stride,x//stride])
        if label<=0:continue
        if cell not in chosen or p[2]<chosen[cell][0][2]: chosen[cell]=p,label
    names.update(label for _,label in chosen.values())
    if not names:return None
    label,count=names.most_common(1)[0]
    if count<6 or count<.8*sum(names.values()):return None
    evidence=Counter()
    for p,other in chosen.values():
        if other!=label:continue
        q=T[:3,:3]@p+T[:3,3]
        cell=project(q,cur['K'],cur['depth'].shape)
        if cell is None:continue
        x,y=cell; d=cur['depth'][y,x]
        if not np.isfinite(d) or d<=.1:continue
        dst=int(target_gt['labels'][y//stride,x//stride])
        if dst<=0:continue
        tol=.04+.015*q[2]
        cls='nearer_surface' if d<q[2]-tol else 'farther_surface' if d>q[2]+tol else 'compatible_depth'
        evidence[cls,dst==label]+=1
    if sum(evidence.values())<max(6,.5*count):return None
    by_state=Counter()
    for (cls,_),size in evidence.items():by_state[cls]+=size
    cls,n=by_state.most_common(1)[0]
    if n<.75*sum(evidence.values()):return None
    return cls, evidence[cls,True]/n


def grade(clip, inputs, stock):
    raw=(clip/'manifest.json').read_bytes(); m=json.loads(raw); baseline=json.loads(stock.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=baseline['clip_manifest_sha256']:raise ValueError('Not the scored route')
    keep=set(baseline['retained_capture_ids']); history=defaultdict(lambda:deque(maxlen=MAX_PRIORS))
    states=Counter(); grades=defaultdict(Counter); calls=0; cpu=0.; seen=set()
    for t,r,rel in clip_order(m):
        with np.load(clip/rel,allow_pickle=False) as sensor:f=load_capture(inputs,r,t,sensor)
        fid=identifier('keyframe',r,f['session_id'],f['seq'])
        if fid not in keep:continue
        seen.add(fid)
        parts=defaultdict(list)
        for s in f['surfaces']:
            p=s['points_camera']; owner=s.get('entity_id')
            if owner is not None and len(p)>=3:parts[str(owner)].append(p)
        parts={k:np.concatenate(v) for k,v in parts.items()}; done=set(parts)
        predicted=[]
        for g,prior,gt0 in reversed(history[r,f['session_id']]):
            if t-g['stamp_ns']>MAX_AGE_NS:break
            for name in sorted(prior.keys()-done):
                done.add(name); calls+=1
                tic=time.perf_counter(); result=patch_evidence(g,f,prior[name]); cpu+=time.perf_counter()-tic
                state=result['state'] if result else 'not_comparable'; states[state]+=1
                if state not in ('not_comparable','inconclusive'):predicted.append((state,g,prior[name],gt0))
        with np.load(clip/'evaluation'/rel,allow_pickle=False) as a:gt={k:a[k] for k in ('T_world_camera','labels')}
        for state,g,p,gt0 in predicted:
            answer=oracle(g,f,p,gt0,gt,m['evaluation']['stride'])
            if answer is None:grades[state]['ungraded']+=1
            else:
                cls, same=answer; grades[state][cls]+=1
                if cls==state and same>=.75:grades[state]['also_same_gt_instance']+=1
        history[r,f['session_id']].append(({k:f[k] for k in ('robot_id','session_id','stamp_ns','calibration_id','T_local_camera','depth','K')},parts,gt))
    if seen!=keep:raise ValueError('Missing retained captures')
    return dict(schema=1,manifest_sha256=baseline['clip_manifest_sha256'],retained=len(seen),
                scope='source-local IDs absent from the current retained frame, lately measured in this session; no publishing, moving or deleting',
                cases=calls,states=dict(states),independent_named_ray_grades=dict(grades),
                grade_note='also_same_gt_instance is a subset of agreeing geometry, not an extra event; compatible depth alone does not establish identity',
                inspect_cpu_wall_ms_per_attempt=1000*cpu/calls if calls else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('clip','inputs','stock','out'):p.add_argument(key,type=Path)
    a=p.parse_args()
    result=grade(a.clip,a.inputs,a.stock)
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
