"""Read-only hypothetical promotion of persistent source segments. Not imported by mapping.

Freeze hypotheses using only terminal-prefix *estimated* local poses, measured
surface points/descriptors and source IDs. Then score them, including background
and mixed hypotheses, using the independent Gazebo renderer.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np

from score_entities import APP, BACKGROUND, POLICY, classify, surface_votes


GATE = dict(min_support=8, capture_window=12, min_quality=.30, min_translation=.12,
            min_rotation_deg=6., min_thumbnail_delta=.12, min_dino=.80,
            contact_radius=.10, min_contact=.25, min_thickness=.035, min_width=.08,
            min_solid_ratio=.04, longest_axis_limit=1.6)


def distinct(a,b):
    R=a['pose'][:3,:3].T@b['pose'][:3,:3]
    delta=math.degrees(math.acos(np.clip((np.trace(R)-1)*.5,-1.,1.)))
    return (a['stamp']!=b['stamp'] and (np.linalg.norm(a['pose'][:3,3]-b['pose'][:3,3])>=GATE['min_translation'] or
            delta>=GATE['min_rotation_deg']) and np.abs(a['thumb']-b['thumb']).mean()>=GATE['min_thumbnail_delta'])


def same_surface(a,b):
    if not distinct(a,b) or a['dino'].shape!=b['dino'].shape or float(a['dino']@b['dino'])<GATE['min_dino']:
        return False
    delta=a['points'][:,None,:]-b['points'][None,:,:]
    d2=np.einsum('ijk,ijk->ij',delta,delta)
    return min((d2.min(axis=ax)<GATE['contact_radius']**2).mean() for ax in (0,1))>=GATE['min_contact']


def plausible_shape(p):
    p=p-np.median(p,axis=0)
    axes=np.linalg.svd(p,full_matrices=False)[2]
    ext=np.sort(np.diff(np.percentile(p@axes.T,[5,95],axis=0),axis=0)[0])
    return (ext[0]>=GATE['min_thickness'] and ext[1]>=GATE['min_width'] and
            ext[0]>=GATE['min_solid_ratio']*ext[-1] and ext[-1]<=GATE['longest_axis_limit'])


def candidate(views):
    views=views[-GATE['capture_window']:]
    edges={(i,j) for i,j in combinations(range(len(views)),2) if same_surface(views[i],views[j])}
    for i,j,k in combinations(range(len(views)),3):
        if {(i,j),(i,k),(j,k)}<=edges and plausible_shape(np.vstack([views[r]['points'] for r in (i,j,k)])):
            return True
    return False


def select(folder,state,prefix):
    tracks=defaultdict(list)
    assigned=set()
    included={}
    for robot,source in state['robots'].items():
        # Score only when all retained keyframes were independently associated;
        # per-source counts then give the terminal prefix without consulting
        # simulator poses, pose errors, object labels, or shared map.
        for fid in state['sessions'][source]['keyframe_ids'][:prefix[robot]]:
            if not re.fullmatch(r'[a-f0-9]{20}',fid):
                raise ValueError('Bad frame identifier')
            with np.load(folder/f'frame-{fid}.npz',allow_pickle=False) as f:
                m=json.loads(str(f['metadata'].item()))
                if (m['id'],m['robot_id'],m['source_id'])!=(fid,robot,source):
                    raise ValueError('Source provenance mismatch')
                included[fid]=(robot,m['stamp_ns'])
                T=f['T_local_camera']
                thumb=f['rgb'][::16,::16].mean(axis=2).astype(np.float32)
                thumb=(thumb-thumb.mean())/(thumb.std()+1.)
                for j,s in enumerate(m['surfaces']):
                    track=(robot,m['session_id'],s['local_id'])
                    if s['entity_id'] is not None:
                        assigned.add(track)
                    if s['quality']<GATE['min_quality']:
                        continue
                    p=f[f's{j}_points_camera']; d=f[f's{j}_dino']
                    if len(p)<GATE['min_support'] or not len(d) or not np.isfinite(d).all() or np.linalg.norm(d)<1e-6:
                        continue
                    q=p@T[:3,:3].T+T[:3,3]
                    tracks[track].append(dict(stamp=m['stamp_ns'],points=q,dino=d/np.linalg.norm(d),pose=T,thumb=thumb))
                    tracks[track]=tracks[track][-GATE['capture_window']:]
    return included, {t for t,obs in tracks.items() if t not in assigned and candidate(obs)}


def experiment(sim_dir):
    from object_truth import ObjectTruth
    run_id=sim_dir.name
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run_id)/'evidence'
    def load(path): return json.loads(path.read_text())
    report=load(folder/'evaluation.json')
    if report.get('run_id')!=run_id or report['coverage']['missing']!=0 or report['benchmark']['status']!='completed':
        raise ValueError('Need complete terminal run with full keyframe association')
    frames, selected=select(folder,load(folder/'state.json'),{r['robot_id']:r['samples'] for r in report['local']})
    # Everything up to here is prediction; the truth payload opens only now.
    truth=load(sim_dir/'probe-keyframe-truth.json')
    if truth.get('run_id')!=run_id or set(frames)!=set(truth['frames']):
        raise ValueError('Checkpoint prefix does not exactly match optical-truth terminal frames')
    scene=ObjectTruth.from_sdf(sim_dir/'world'/'crossmaps_lab.sdf')
    old=defaultdict(set); votes=defaultdict(Counter)
    for fid,(robot,stamp) in frames.items():
        rec=truth['frames'][fid]
        if (rec['robot'],rec['stamp_ns'])!=(robot,stamp): raise ValueError('Mismatched capture')
        with np.load(folder/f'frame-{fid}.npz',allow_pickle=False) as f:
            m=json.loads(str(f['metadata'].item())); depth=f['depth']; K=f['K']
            labels=scene.label(depth,K,np.array(rec['T_world_camera']),stride=POLICY['stride'])
            for j,s in enumerate(m['surfaces']):
                t=robot,m['session_id'],s['local_id']
                if s['entity_id'] is None and t not in selected: continue
                p=f[f's{j}_points_camera']
                obs,_=classify(surface_votes(p,depth,K,labels,scene.instances,POLICY['stride']),len(p))
                if obs is None: continue
                if t in selected: votes[t][obs]+=1
                if obs!=BACKGROUND and s['entity_id'] is not None: old[robot].add(obs)
    details=[]
    for t in sorted(selected):
        v=votes[t]; top,n=v.most_common(1)[0] if v else (None,0)
        if sum(v.values())<2: verdict='insufficient'
        elif n/sum(v.values())<.70: verdict='mixed'
        elif top==BACKGROUND: verdict='structure'
        elif len(set(v)-{BACKGROUND})>1: verdict='multiple_objects'
        else: verdict='target'
        details.append(dict(robot=t[0],source_segment=t[2],verdict=verdict,
                            label=top,classified_capture_votes=dict(v),
                            target_previously_without_entity=(top not in old[t[0]]) if verdict=='target' else None))
    return dict(run_id=run_id,frames=len(frames),policy=GATE,scope='shadow_only_never_id_source_segments',
                hypotheses=len(details),classes=dict(Counter(d['verdict'] for d in details)),
                recovered_distinct_source_targets=len({(d['robot'],d['label']) for d in details if d['verdict']=='target'}),
                new_distinct_source_targets=len({(d['robot'],d['label']) for d in details if d['target_previously_without_entity']}),
                details=details)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('sim_dir',type=Path)
    print(json.dumps(experiment(p.parse_args().sim_dir),indent=2,allow_nan=False))
