"""Posthoc source-pose drift audit. No estimator, ROS/world commands or fitting.

All comparisons use base frames, never camera-optical yaw. Each local odometry
trajectory receives exactly one rigid alignment at its first capture.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def heading(T):
    return float(np.degrees(np.arctan2(T[1,0],T[0,0])))


def errors(estimated,truth):
    xyz=float(np.linalg.norm(estimated[:3,3]-truth[:3,3]))
    yaw=(heading(estimated)-heading(truth)+180.)%360.-180.
    return xyz,yaw


def summarize(diffs):
    vals=np.asarray(diffs,dtype=float)
    tr,yaw=np.sqrt(np.mean(vals**2,axis=0))
    return dict(n=len(vals),translation_rmse_m=float(tr),yaw_rmse_deg=float(yaw),
                max_translation_m=float(np.max(vals[:,0])),max_abs_yaw_deg=float(np.max(np.abs(vals[:,1]))),
                final_translation_m=float(vals[-1,0]),final_yaw_error_deg=float(vals[-1,1]))


def alignment_change(reference,now,base_in_b):
    # The translation component of A<-B is the position of B's LOCAL ORIGIN.
    # A rotating transform can move that origin by meters without moving the
    # current vehicle that far. Report both quantities, not just |delta t|.
    origin,yaw=errors(reference,now)
    at_base,base_yaw=errors(reference@base_in_b,now@base_in_b)
    return dict(origin_shift_m=origin,abs_transform_yaw_change_deg=abs(yaw),
                base_error_if_reference_kept_m=at_base,abs_base_yaw_error_deg=abs(base_yaw))


def audit(clip):
    clip=Path(clip)
    data=(clip/'manifest.json').read_bytes()
    m=json.loads(data)
    if m['mode'] not in ('whole_maze_retained_keyframes','isolated_gazebo_whole_maze_systematic_bursts'):
        raise ValueError('Expected registered whole-maze replay scope')
    if set(m['robots'])!={'rover_a','rover_b'} or m['route_status']!='completed':
        raise ValueError('Need a complete two-source simulator route')
    tracks={}
    report=dict(mode=m['mode'],run_id=m['route_run_id'],input_manifest_sha256=hashlib.sha256(data).hexdigest(),
                local_pose_source=m['local_pose_source'],per_rover={})
    for r,rows in m['robots'].items():
        T_camera_base=np.linalg.inv(m['T_base_camera'][r])
        states={}
        diffs=[]
        for row in rows:
            t,rel=row['stamp_ns'],row['path']
            if rel!=f'{r}/{t}.npz' or t in states or (states and t <= next(reversed(states))):
                raise ValueError('Reordered, duplicate or unbound capture')
            with np.load(clip/rel,allow_pickle=False) as inp,np.load(clip/'evaluation'/rel,allow_pickle=False) as gt:
                if int(inp['stamp_ns'])!=t: raise ValueError('Capture timestamp changed')
                L=inp['T_local_camera']@T_camera_base
                W=gt['T_world_camera']@T_camera_base
            world_from_local=W@np.linalg.inv(L)
            if not diffs: initial=world_from_local
            if not np.all(np.isfinite(world_from_local)): raise ValueError('Invalid source pose')
            diffs.append(errors(initial@L,W))
            states[t]=(L,world_from_local)
        if not states: raise ValueError('Missing source captures')
        tracks[r]=states
        report['per_rover'][r]=summarize(diffs)
    a,b=tracks['rover_a'],tracks['rover_b']
    if list(a)!=list(b):
        report['hold_comparison']='not scored: asynchronous captures; no interpolated pairs'
        return report
    H={t:np.linalg.inv(X)@b[t][1] for t,(_,X) in a.items()}
    holds=[]
    for w in m['route_windows']:
        ts=[t for t in a if w['start_ns']<=t<=w['end_ns']]
        # Pick the upper median actual paired stamp of a hold (no fits or timing interpolation).
        holds.append((w,ts,ts[len(ts)//2] if ts else None))
    reference=next((t for w,_,t in holds if w['id']=='reading_nook'),None)
    if reference is None: raise ValueError('First shared reading-nook hold has no paired capture')
    report.update(reference_hold='reading_nook',reference_stamp_ns=reference,holds=[])
    previous=None
    for w,ts,t in holds:
        rec=dict(phase=w['id'],kind=w['kind'],selected_pairs=len(ts),stamp_ns=t)
        if t is not None:
            rec['ideal_A_from_B_xyz_m']=H[t][:3,3].tolist()
            rec['ideal_A_from_B_yaw_deg']=heading(H[t])
            rec['versus_reading_nook']=alignment_change(H[reference],H[t],b[t][0])
            if previous is not None:
                rec['versus_previous_observed_hold']=alignment_change(H[previous],H[t],b[t][0])
            previous=t
        report['holds'].append(rec)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=dict(schema=1,kind='grader_only_pose_source_audit',reports=[audit(p) for p in args.clips],
                method='T_world_local(t) = T_world_base_GT(t) inv(T_local_base_input(t)); local error compares the first T_world_local times current T_local_base to truth. Translation is 3D Euclidean metres; yaw is wrapped horizontal heading in degrees. Each retained exposure has equal weight.',
                hold_method='For synchronous sources H(t)=inv(T_world_local_A(t)) T_world_local_B(t), mapping B local coordinates to A local coordinates. Evaluate H at the upper-median sampled timestamp of each hold. No world alignment or cross-time synchronization is fitted.',
                limits='Different capture schedules and pose sources are not a controlled ablation. Large source drift can make a single fixed transform inconsistent but cannot identify the cause of an individual rejected constraint.')
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
