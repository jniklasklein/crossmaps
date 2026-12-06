"""Separate published terminal decisions from hindsight witness feasibility.

No matcher state changes, no oracle or decision exported into prediction.
Only stored terminal truth and source captures are scored. Oracle camera
poses are an explicitly separate diagnostic, never a matching configuration.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
from itertools import product
import json
import linecache
from pathlib import Path
import sys

import numpy as np

from replay_part_links import load_inputs
from score_entities import load_cohort,uid
from score_recorded_shared_ids import terminal_snapshot
from collab_object_certificates import _observation,_matches,_pair_inputs,_independent_witness
from collab_compact_links import _candidate,_match


LEVELS=('no clean owner on both rovers','owner absent from evidence window','no eligible observation on both sides',
        'no eligible broad-phase capture pair','no bidirectional measured witness','only weak/repeated witnesses',
        'two strong independent measured witnesses')


def exact_majority(v):
    if not v:return None
    t,n=v.most_common(1)[0]
    return t if n>=.7*sum(v.values()) else None


def traced_gate(fn,a,b,failures):
    """Record the actual predicate return site, without editing thresholds."""
    code=fn.__code__;prior=sys.getprofile()
    def trace(frame,event,arg):
        if frame.f_code is code and event=='return' and (arg is None or arg is False or isinstance(arg,np.bool_) and not arg):
            clause=linecache.getline(code.co_filename,frame.f_lineno).strip()
            failures[fn.__name__+': '+clause]+=1
    sys.setprofile(trace)
    try:return fn(a,b)
    finally:sys.setprofile(prior)


def replay_gates(b,entities,owners,truth,oracle):
    obs={}; results=[]
    for owner in sorted(set(x for pair in owners for x in pair)):
        if owner not in entities:continue
        e=entities[owner];options=[]
        for fid in e['frames'][:5]:
            f=b.keyframes[fid];sub=b.submaps[f['submap_id']]
            pose=np.asarray(truth[fid]['T_world_camera']) if oracle else sub['T_world_submap']@f['T_submap_camera']
            own=[s for s in f['surfaces'] if s.get('entity_id')==e['local_id'] and s.get('quality',0)>=.3]
            m=_observation(f,owner,own,pose)
            if m is not None:m['tone']=np.median(m['cols'],axis=0);options.append(m)
        obs[owner]=options
    for u,v in owners:
        counts=Counter();fails=Counter();ws=[];a=obs.get(u,[]);z=obs.get(v,[])
        if not all(k in entities for k in (u,v)):stage=1;compact=None
        else:
            compact=any(entities[k]['local_id'].startswith('mask:part:') for k in (u,v))
            if compact:a=[m for m in a if m['extent']<=.7];z=[m for m in z if m['extent']<=.7]
            for x,y in product(a,z):
                counts['pairs']+=1
                if not traced_gate(_candidate if compact else _pair_inputs,x,y,fails):continue
                counts['broad']+=1
                w=traced_gate(_match if compact else _matches,x,y,fails)
                if w:
                    counts['witness']+=1;ws.append(w)
                    if w['overlap']>=.5 and max(w['coverages'])>=.60:counts['strong']+=1
            stage=(2 if not a or not z else 3 if not counts['broad'] else 4 if not ws else
                   6 if _independent_witness(ws,b) else 5)
        strong=[w for w in ws if w['overlap']>=.50 and max(w['coverages'])>=.60]
        results.append(dict(uids=[u,v],stage=stage,descriptor_branch='compact' if compact else 'object',
                            direct_captures=[len(a),len(z)],strong_capture_counts=[len({w['frames'][i] for w in strong}) for i in (0,1)],
                            actual_predicate_reject_sites=fails,**counts))
    return max(results,key=lambda x:(x['stage'],x.get('strong',0),x.get('witness',0),x.get('broad',0)),default=dict(stage=0))


def audit(run,actual):
    info=json.loads(actual.read_text());frozen=json.loads((run/'probe-keyframe-truth.json').read_text())
    snap=terminal_snapshot(run,frozen)
    if (info.get('run')!=run.name or info.get('frozen_truth_sha256')!=hashlib.sha256((run/'probe-keyframe-truth.json').read_bytes()).hexdigest()):
        raise ValueError('Expected matching actual terminal report')
    recorded={(fid,str(s)):str(e) for fid,s,e in snap['inferred_memberships'] if e is not None}
    # Freeze the published edge table *before* consulting endpoint votes.
    links=list(snap['entity_links']);cohort=load_cohort(run,physical_surfaces=True)
    votes=defaultdict(Counter);hits=defaultdict(lambda:defaultdict(set));source={};local={}
    for r in cohort['rows']:
        own=recorded.get((r['frame'],r['raw_sid']),r['raw_eid'])
        if own is None:continue
        u=uid('entity',r['robot'],r['session'],str(own));source[u]=r['robot'];local[u]=str(own)
        if r['truth'] is not None:
            votes[u][r['truth']]+=1;hits[u][r['truth']].add(r['frame'])
    names={k:exact_majority(v) for k,v in votes.items()}
    missed={k:v for k,v in info['objects'].items() if v['role']=='furnishing' and not v['correct_shared_id']
            and min(x['best_single_id_captures'] for x in v['source_support'].values())>=2}
    b,frames,_=load_inputs(run);entities=b._entity_evidence()
    # Scope the retrospective pose comparison correctly. A later saved graph
    # cannot be relabelled as the original terminal solve.
    fids=set(frozen['frames']);future_loops=sum(e['kind']=='loop' and not {e['source_frame'],e['target_frame']}<=fids
        for e in b.constraints.values())
    rows={}
    for name,meta in missed.items():
        pure=[[k for k,t in names.items() if t==name and source[k]==robot] for robot in ('rover_a','rover_b')]
        clean=list(product(*pure))
        exact=[]
        for e in links:
            if all(names.get(k)==name for k in e['members']):
                exact.append({k:e.get(k) for k in ('id','members','state','active','alignment_valid','compatible_current')})
        split_support={r:sorted([dict(owner=local[k],uid=k,views=len(e[name]),majority=names[k],
            this_obs=votes[k][name],all_obs=sum(votes[k].values())) for k,e in hits.items() if name in e and source[k]==r],
            key=lambda x:(-x['views'],x['uid'])) for r in ('rover_a','rover_b')}
        occupied={k for e in links if e.get('state')=='accepted' and all(e.get(t) is True for t in ('active','alignment_valid','compatible_current'))
                  for k in e['members']}
        rows[name]=dict(support=split_support,majority_candidate_pairs=len(clean),
            without_already_effectively_linked_endpoints=sum(not occupied.intersection(p) for p in clean),
            actual_correct_terminal_edges=exact,
            diagnostic_estimated=replay_gates(b,entities,clean,frozen['frames'],False),
            diagnostic_perfect_pose=replay_gates(b,entities,clean,frozen['frames'],True))
    return dict(run=run.name,scored_frames=len(frames),terminal_links=len(links),post_terminal_saved_loops=future_loops,
                gate_levels=LEVELS,targets=rows,
                scope='Only actual_correct_terminal_edges reports a historical decision. Best stages are offline direct RGB-D witness feasibility on <=5 selected source captures, ignoring scheduler, rivals, occupied owners, and exclusion. No held-view or pooled native decision is inferred. Estimated geometry uses latest saved rotations/translations; perfect-pose uses Gazebo only as a judge-side counterfactual.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('actual',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('Use a fresh derived output')
    trial=audit(a.run,a.actual)
    with a.output.open('x') as fp:json.dump(trial,fp,indent=2,allow_nan=False);fp.write('\n')
