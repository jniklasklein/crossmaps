"""Is a shared instance still correct if the estimated alignment is wrong?

Translate ONLY rover B's already-estimated shared-world submap transforms,
holding original camera captures, intrinsics, raw part identities, learned
descriptors and local trajectories fixed. This is a failure stress, not a
precision benchmark with a known-negative pair for each perturbation. Large
objects may correctly match under a bad alignment. Judge labels independently
against each camera's original Gazebo truth after predictions are frozen.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

from replay_part_links import APP, compare_arms, load_inputs
from score_entities import load_cohort, score_cohort


MODES=('baseline','symmetric','anchor')
OFFSETS=((0.,0.),(.08,0.),(-.08,0.),(0.,.08),(0.,-.08),
         (.40,0.),(-.40,0.),(0.,.40),(0.,-.40))


def shift_maps(backend,frames,dx,dy):
    b=copy.copy(backend)
    b.submaps=backend.submaps.copy()
    changed={f['submap_id'] for f in frames if f['robot_id']=='rover_b'}
    if not changed or changed & {f['submap_id'] for f in frames if f['robot_id']!='rover_b'}:
        raise ValueError('Need disjoint source maps for the two rovers')
    move=np.eye(4);move[:2,3]=[dx,dy]
    for key in changed:
        m=backend.submaps[key]
        b.submaps[key]=dict(m,T_world_submap=move@m['T_world_submap'])
    return b


def summarize(score,snapshot,nominal):
    c=score['collaborative']
    edges={e['id']:e['members'] for e in snapshot['entity_links']}
    correct={x['truth'][0] for x in c['link_results'] if x['outcome']=='correct'}
    wrong=[]
    for x in c['link_results']:
        if x['outcome']!='wrong':continue
        touches=sorted({nominal[m] for m in edges[x['link']] if m in nominal})
        wrong.append(dict(endpoint_truth=x['truth'],previously_correct_object=touches))
    return dict(correct_links=c['correct_links'],wrong_links=c['wrong_links'],unscored=c['unscored_links'],
                structure_only=c['structure_only_links'],correct_objects=sorted(correct),wrong=wrong)


def run(folder,modes=MODES,offsets=OFFSETS):
    b,frames,ids=load_inputs(folder)
    snapshots={}
    for offset in offsets:
        shifted=shift_maps(b,frames,*offset)
        arms=compare_arms(shifted,frames,ids,folder.name,modes)
        snapshots[offset]={a:row['snapshot'] for a,row in arms.items()}
    # No oracle information above this point.
    cohort=load_cohort(folder);nominal={};out=[]
    for xy in offsets:
        arms={}
        for a,snap in snapshots[xy].items():
            score=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)
            if xy==(0.,0.):
                edges={e['id']:e['members'] for e in snap['entity_links']}
                nominal[a]={m:r['truth'][0] for r in score['collaborative']['link_results']
                            if r['outcome']=='correct' for m in edges[r['link']]}
            arms[a]=summarize(score,snap,nominal[a])
        out.append(dict(rover_b_xy_displacement_m=xy,arms=arms))
    code={p:hashlib.sha256((APP/p).read_bytes()).hexdigest() for p in (
        'collab_anchor_parts.py','collab_part_links.py','collab_backend.py')}
    return dict(run=folder.name,pose_source='checkpoint estimated shared-world; rover B shifted in XY',
                captures=len(frames),code_sha256=code,offsets=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--arms',choices=MODES,nargs='+',default=MODES)
    p.add_argument('--output',type=Path,help='Write new file only. Never changes a recording.')
    args=p.parse_args()
    reports=[run(d,args.arms) for d in args.runs]
    data=json.dumps(reports,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(data)
    else: print(data,end='')
