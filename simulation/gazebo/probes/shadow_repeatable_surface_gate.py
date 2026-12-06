"""Terminal first-acquisition stress test, not a mapper or baseline performance claim.

Freeze split repeatability, then ask for measured color/surface coincidence in
all four even/odd capture combinations. No Gazebo geometry, names or prior
publication enter a candidate or its physical test. For incremental scoring
only, remove all endpoints already published, including scene-local aliases.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from compare_owner_cues import owners,grade
from shadow_repeatable_owner_cues import split,consensus
from replay_part_links import load_inputs
from score_entities import uid,BACKGROUND,load_cohort
from score_scene_graph import observation_votes,node_names,validated_scene_history
from score_owner_conversion import conversion
from collab_object_certificates import _pixels,_photo_distance
from collab_replay_cutoff import NAME,LIMIT


def cloud(p,c):
    p,c=np.concatenate(p),np.concatenate(c)
    _,take=np.unique(np.floor(p/.025).astype(np.int32),axis=0,return_index=True)
    if len(take)>384:take=take[np.linspace(0,len(take)-1,384,dtype=int)]
    p,c=p[take],c[take]
    if len(p)<12:return
    dirs=np.linalg.svd(p-np.median(p,axis=0),full_matrices=False)[2]
    q=np.quantile(p@dirs.T,[.05,.95],axis=0)
    return p,c,np.sort(q[1]-q[0])[::-1]


def banks(b,fs):
    pts=defaultdict(list);cols=defaultdict(list)
    for f in fs:
        sm=b.submaps[f['submap_id']]
        if not sm['aligned']:continue
        tf=sm['T_world_submap']@f['T_submap_camera']
        for s in f['surfaces']:
            if s['entity_id'] is None or s['quality']<.3:continue
            u=uid('entity',f['robot_id'],f['session_id'],str(s['entity_id']))
            xyz=s['points_camera']@tf[:3,:3].T+tf[:3,3]
            good,c=_pixels(xyz,tf,f['K'],f['depth'],f['rgb'],tolerance=.035)
            if good.sum()>=4:pts[u].append(xyz[good]);cols[u].append(c[good])
    return {u:c for u in pts if (c:=cloud(pts[u],cols[u])) is not None}


def physical(a,b):
    if a is None or b is None:return False,False
    size=bool(np.all(np.minimum(a[2][:2],b[2][:2])>=.5*np.maximum(a[2][:2],b[2][:2])))
    if not size:return False,False
    rates=[]
    delta=a[0][:,None,:]-b[0][None,:,:]
    d2=np.einsum('ijk,ijk->ij',delta,delta)
    for l,r,sq in ((a,b,d2),(b,a,d2.T)):
        i=sq.argmin(axis=1)
        mask=(sq[np.arange(len(i)),i]<=.04**2)&(_photo_distance(l[1],r[1][i])<24)
        if mask.sum()<6:return True,False
        q=l[0][mask];axes=np.linalg.svd(q-q.mean(axis=0),compute_uv=False)/np.sqrt(len(q))
        if axes[1]<.018:return True,False
        rates.append(float(mask.mean()))
    return True,min(rates)>=.45 and max(rates)>=.65


def predict_arms(b,frames):
    """Unscored prediction only. No occupied roster or judge; safe on prefixes."""
    from compare_owner_cues import predict
    arms={k:set() for k in ('mutual_cues','split','split_size','split_size_contact')}
    def sources(fs):
        return {f['robot_id'] for f in fs if b.submaps[f['submap_id']]['aligned']}
    if len(sources(frames))<2:return arms
    roster=owners(b,frames);left,right=sorted(roster);parts=split(frames)
    if any(len(sources(fs))<2 for fs in parts):
        arms['mutual_cues']=predict(roster[left],roster[right])[0]['geometry_dino']
        return arms
    basic,repeat=consensus(roster,[owners(b,fs) for fs in parts],left,right)
    half=[banks(b,fs) for fs in parts]
    balanced,measured=set(),set()
    for pair in repeat:
        u,v=pair;results=[physical(a.get(u),c.get(v)) for a in half for c in half]
        if all(r[0] for r in results):balanced.add(pair)
        if all(r[1] for r in results):measured.add(pair)
    return dict(mutual_cues=basic,split=repeat,split_size=balanced,split_size_contact=measured)


def evaluate(path):
    path=path.resolve();b,frames,_=load_inputs(path)
    order=[f['id'] for f in frames];predictions=predict_arms(b,frames)
    # Freeze all four arms before reading the independently measured outcomes.
    frozen=json.loads((path/'probe-keyframe-truth.json').read_bytes());cut=path/NAME
    if cut.is_symlink() or cut.stat().st_size>LIMIT:raise ValueError('Invalid cutoff')
    raw=cut.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=frozen['estimator_cutoff_sha256']:raise ValueError('Changed cutoff')
    steps,error=validated_scene_history(json.loads(raw),path.name,order)
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    by_frame={k:node_names(v) for k,v in observation_votes(cohort,frames).items()}
    votes=defaultdict(Counter)
    for row in by_frame.values():
        for u,n in row.items():votes[u][n]+=1
    named={}
    for u,v in votes.items():
        n,c=v.most_common(1)[0]
        if n is not None and c>=2 and c>=.8*sum(v.values()):named[u]=n
    visible=set.intersection(*(set().union(*v.values()) for v in cohort['visibility'].values()))-{BACKGROUND}
    published={};found=None
    if steps is not None:
        for _,delta in steps:
            for u,g in delta:
                if g is None:del published[u]
                else:published[u]=g
        out=conversion(order,{f['id']:f['robot_id'] for f in frames},cohort['visibility'],by_frame,steps)
        found={n for n,s in out['objects'].items() if s['final_state']=='shared'}
    arms={}
    for key,edges in predictions.items():
        result=dict(all=grade(edges,named,visible))
        if found is not None:
            free={(a,b) for a,b in edges if a not in published and b not in published}
            score=grade(free,named,visible);same=set(score['correctly_named_instances'])&visible
            result.update(unoccupied=score,new_distinct=sorted(same-found),
                          existing_distinct=sorted(same&found),excluded_occupied=len(edges-free))
        arms[key]=result
    return dict(run=path.name,captures=len(frames),policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scene_history=error or 'recorded including aliases',published_members=len(published) if found is not None else None,
                baseline_distinct=len(found) if found is not None else None,arms=arms,
                scope='Offline terminal only, four correlated split capture banks; a repeated named owner is not a pure whole-object mask. Unknown edges are not successes.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a new report outside recordings')
    s=json.dumps(evaluate(a.run),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(s)
    else:print(s,end='')
