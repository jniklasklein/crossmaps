"""Terminal source-owner association controls, conditional on measured poses.

Diagnostic, not a geometry-only SLAM system. Both rankings see the same raw
source IDs, same pooled observations, identical aligned poses and candidate
gate. No Gazebo labels or prior shared-ID decisions are available to predict().
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from replay_part_links import load_inputs
from score_entities import BACKGROUND, load_cohort, uid
from score_scene_graph import observation_votes, node_names

RADIUS=.50   # metres; shared by both retrieval arms


def unit(x):
    x=np.asarray(x,dtype=float); norm=np.linalg.norm(x)
    return x/norm if x.ndim==1 and norm>1e-8 and np.isfinite(norm) else None


def owners(backend,frames):
    tracks=defaultdict(list); space=set(); robots=set()
    for f in frames:
        sm=backend.submaps[f['submap_id']]
        if not sm['aligned']:continue
        transform=sm['T_world_submap']@f['T_submap_camera']
        space.add(f['feature_space_id']); robots.add((f['robot_id'],f['session_id']))
        grouped=defaultdict(list)
        for s in f['surfaces']:
            if s['entity_id'] is None:continue
            p=np.asarray(s['points_camera']); d=unit(s.get('dino',[]))
            if p.ndim!=2 or p.shape[1]!=3 or d is None:continue
            p=p[np.isfinite(p).all(axis=1)&(p[:,2]>0)]
            if not len(p):continue
            grouped[str(s['entity_id'])].append((p,d))
        for raw,rows in grouped.items():
            m=uid('entity',f['robot_id'],f['session_id'],raw)
            # One spatial/appearance vote per capture, irrespective of how many
            # samples a large owner contributes on repeated views.
            center=np.median(np.concatenate([p for p,_ in rows]),axis=0)
            tracks[f['robot_id'],m].append((transform[:3,:3]@center+transform[:3,3],
                                            np.mean([d for _,d in rows],axis=0)))
    if len(space)!=1 or len(robots)!=2 or len({r for r,_ in robots})!=2:
        raise ValueError('Two aligned rover sessions and one visual feature space required')
    out={r:{} for r,_ in robots}
    for (r,m),rows in tracks.items():
        if len(rows)<2:continue
        d=unit(np.mean([d for _,d in rows],axis=0))
        if d is not None:out[r][m]=(np.median([p for p,_ in rows],axis=0),d)
    return out


def predict(a,b):
    scores={'geometry':{},'geometry_dino':{}}
    for u,(x,d) in a.items():
        for v,(y,e) in b.items():
            distance=np.linalg.norm(x-y)
            if distance>RADIUS:continue
            if d.shape!=e.shape:raise ValueError('Feature dimensions differ')
            geo=distance/RADIUS; appearance=(1.-np.clip(d@e,-1.,1.))/2.
            scores['geometry'][u,v]=geo
            scores['geometry_dino'][u,v]=(geo+appearance)/2
    def unique(rows):
        rows=sorted(rows)
        return rows[0][1] if len(rows)==1 or rows[1][0]-rows[0][0]>1e-8 else None
    out={}
    for method,edges in scores.items():
        left=defaultdict(list);right=defaultdict(list)
        for (u,v),score in edges.items():left[u].append((score,v));right[v].append((score,u))
        u1={u:unique(vs) for u,vs in left.items()};v1={v:unique(us) for v,us in right.items()}
        out[method]={ (u,v) for u,v in u1.items() if v is not None and v1[v]==u }
    return out,set(scores['geometry'])


def grade(edges,names,visible):
    counts=Counter(); found=set(); wrong=Counter()
    for u,v in edges:
        n,m=names.get(u),names.get(v)
        if n is None or m is None: counts['mixed_or_unscored']+=1
        elif BACKGROUND in (n,m):
            counts['coarse_background' if n==m else 'different']+=1
        elif n!=m:
            counts['different']+=1;wrong[n+' vs '+m]+=1
        else: counts['same_named']+=1;found.add(n)
    known=counts['same_named']+counts['different']
    return dict(predictions=len(edges),same_named=counts['same_named'],different=counts['different'],
            mixed_or_unscored=counts['mixed_or_unscored'],coarse_background=counts['coarse_background'],
            judged_precision=counts['same_named']/known if known else None,
            correctly_named_instances=sorted(found),correct_visible_on_both=len(found&visible),
            distinct_visible_on_both=len(visible),visible_recall=len(found&visible)/len(visible) if visible else None,
            false_named_pairs=dict(sorted(wrong.items())))


def evaluate(folder):
    backend,frames,_=load_inputs(folder)
    roster=owners(backend,frames); left,right=sorted(roster)
    predicted,candidates=predict(roster[left],roster[right])
    cohort=load_cohort(folder,physical_surfaces=True,include_point_votes=True)
    terminal=cohort['terminal_snapshot']
    if terminal['run_id']!=folder.name or terminal['sample']!='terminal':raise ValueError('Invalid cutoff')
    group={m['id']:g['id'] for g in terminal['global_entities'] for m in g['members']}
    direct=set(); other=0
    for e in terminal['entity_links']:
        if not(e.get('active') and e.get('compatible_current') and e.get('alignment_valid') and
               e.get('state')=='accepted' and len(e['members'])==2):continue
        u,v=e['members']
        if u not in group or group[u]!=group.get(v):continue
        if u not in roster[left]: u,v=v,u
        if u in roster[left] and v in roster[right]:direct.add((u,v))
        else:other+=1
    predicted['recorded_direct_confirmations_on_roster']=direct
    sightings=defaultdict(list)
    for by_member in observation_votes(cohort,frames).values():
        for m,name in node_names(by_member).items():sightings[m].append(name)
    # A label must hold in >=80% of all classified/unknown capture votes, in
    # >=2 distinct captures. This does not classify mixed track boundaries.
    names={}
    for m,observations in sightings.items():
        votes=Counter(n for n in observations if n is not None)
        if votes:
            n,c=votes.most_common(1)[0]
            if c>=2 and c>=.8*len(observations):names[m]=n
    common=set.intersection(*(set().union(*views.values()) for views in cohort['visibility'].values()))-{BACKGROUND}
    available=({names[u] for u in roster[left] if u in names}&{names[v] for v in roster[right] if v in names}) &common
    return dict(schema=1,run=folder.name,cutoff_captures=len(frames),policy_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Same two aligned source rosters (>=2 captures, direct owner, valid DINO); terminal estimated poses. No new tracking, oracle poses or online timings.',
        radius_m=RADIUS,owner_pool={r:len(ms) for r,ms in sorted(roster.items())},gated_combinations=len(candidates),
        confirmed_outside_gate=len(direct-candidates),confirmed_outside_roster=other,ground_truth_roster_ceiling=len(available),
        shared_gate_ceiling=len({names[u] for u,v in candidates if u in names and names[u]==names.get(v)} &common),
        visible_on_both=len(common),scores={k:grade(es,names,common) for k,es in predicted.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    s=json.dumps(evaluate(args.run.resolve()),sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(s)
    else: print(s,end='')
