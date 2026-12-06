"""Attribute losses at each stage of the production RGB-D furnishing linker.

Use the frozen capture cohort and newly solved estimated graph. Object truth
labels and rendered poses are exclusively a final judge; the estimator never
gets a list of the desired instances or candidate pairs. The scorer counts
distinct objects, not multiple local parts on an object as extra recoveries.
"""
from collections import Counter,defaultdict
import argparse,json
from pathlib import Path
from itertools import combinations
import numpy as np
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_rendezvous_registration import run_match
from score_entities import load_cohort,classify,score_cohort,uid
import collab_object_certificates as C


def weak_to_strong(rows):
    best={}
    for stage,names in rows:
        for n in names:best[n]=stage
    return {stage:sorted(n for n,v in best.items() if v==stage) for stage,_ in rows}


def experiment(directory,compact=False):
    b,fs,_=load_inputs(directory)
    if compact:
        from replay_compact_parts import augment
        from score_rendezvous_registration import terminal_backend
        fs=augment(fs)
        arm=terminal_backend(b,fs,dict(b.config,object_rgbd_certificates=True,
                             rendezvous_registration=True,compact_part_links=True))
        arm._optimize();arm._update_entities()
        return compact_score(directory,arm,fs)
    arm,_=run_match(b,fs,True)
    return score(directory,arm)


def compact_score(directory,arm,fs):
    """Scoring-only attribution: ask at which gate the actual correct owner pair disappears.

    The estimator has already returned. Enumerating true pairs *now* gives
    an upper bound before budgets/rival/duplicate gates; this is not recall.
    """
    from collab_compact_links import _candidate,_match
    entities=arm._entity_evidence(); ids=arm.inferred_memberships
    snap=graph(arm,directory.name,'terminal')
    cohort=load_cohort(directory,physical_surfaces=True,include_point_votes=True,
                       predicted_surfaces={f['id']:f['surfaces'] for f in fs})
    coll=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)['collaborative']
    votes=defaultdict(Counter);totals=Counter()
    for row in cohort['rows']:
        fid,sid=row['frame'],row['raw_sid']; eid=ids.get((fid,sid),row['raw_eid'])
        if eid is None:continue
        k=uid('entity',row['robot'],row['session'],str(eid))
        vs,n=cohort['point_votes'][fid,sid];votes[k].update(vs);totals[k]+=n
    names={k:classify(v,totals[k])[0] for k,v in votes.items()}
    keys=('whole_source_owner','two_direct_captures_each','stable','broad_candidate',
          'bilateral_rgbd','independent_bilateral_witnesses')
    stages={key:set() for key in keys}
    for name in coll['shared_visible_names']:
        if name.startswith('architecture/'):continue
        owners=[k for k in entities if names.get(k)==name]
        if len({entities[k]['robot_id'] for k in owners})<2:continue
        stages[keys[0]].add(name);obs={}
        for k in owners:
            e=entities[k];os=[]
            for fid in e['frames'][:5]:
                f=arm.keyframes[fid];sub=arm.submaps[f['submap_id']]
                if not sub['aligned'] or arm.robots.get(f['robot_id'])!=f['source_id']:continue
                ss=[s for s in f['surfaces'] if s['entity_id']==e['local_id'] and s['quality']>=.3]
                o=C._observation(f,k,ss,sub['T_world_submap']@f['T_submap_camera'])
                if o and o['extent']<=.70:
                    o['tone']=np.median(o['cols'],axis=0);os.append(o)
            if len(os)>=2:obs[k]=os
        for i,j in combinations(owners,2):
            if entities[i]['robot_id']==entities[j]['robot_id'] or i not in obs or j not in obs:continue
            if not any(entities[k]['local_id'].startswith('mask:') for k in (i,j)):continue
            stages[keys[1]].add(name)
            if any(np.ptp([o['center'] for o in obs[k]],axis=0).max()>.11+.4*np.median([o['extent'] for o in obs[k]])
                   for k in (i,j)):continue
            stages[keys[2]].add(name);ws=[]
            for left in obs[i]:
                for right in obs[j]:
                    if not _candidate(left,right):continue
                    stages[keys[3]].add(name);w=_match(left,right)
                    if w:stages[keys[4]].add(name);ws.append(w)
            if C._independent_witness(sorted(ws,key=lambda w:-w['score']),arm):stages[keys[5]].add(name)
    return dict(run=directory.name,counts={k:len(v) for k,v in stages.items()},names={k:sorted(v) for k,v in stages.items()})


def score(directory,arm):
    entities=arm._entity_evidence();obs=defaultdict(list)
    for u,e in entities.items():
        if arm.robots.get(e['robot_id']) is None:continue
        for fid in e['frames'][:5]:
            f=arm.keyframes[fid];s=arm.submaps[f['submap_id']]
            if not s['aligned']:continue
            parts=[p for p in f['surfaces'] if p['entity_id']==e['local_id'] and p['quality']>=.3]
            o=C._observation(f,u,parts,s['T_world_submap']@f['T_submap_camera'])
            if o is not None:obs[u].append(o)
    ev=defaultdict(list);checked=set()
    for a,b in C._budgeted_pairs(obs,entities,1200):
        k=(a['uid'],b['uid']);checked.add(k);w=C._matches(a,b)
        if w:ev[k].append(w)
    strong={k for k,ws in ev.items() if C._independent_witness(sorted(ws,key=lambda w:(-w['score'],w['frames'])),arm)}
    snap=graph(arm,directory.name,'terminal')
    ids=arm.inferred_memberships
    cohort=load_cohort(directory,physical_surfaces=True,include_point_votes=True)
    scored=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)['collaborative']
    votes=defaultdict(Counter);counts=Counter()
    for row in cohort['rows']:
        fid,sid=row['frame'],row['raw_sid'];e=ids.get((fid,sid),row['raw_eid'])
        if e is None:continue
        u=uid('entity',row['robot'],row['session'],str(e))
        vs,n=cohort['point_votes'][fid,sid];votes[u].update(vs);counts[u]+=n
    names={u:classify(votes[u],counts[u])[0] for u in entities if u in votes}
    visible={n for n in scored['shared_visible_names'] if not n.startswith('architecture/')}
    def both(ids):
        sets=defaultdict(set)
        for u in ids:
            if names.get(u) in visible:sets[names[u]].add(entities[u]['robot_id'])
        return {n for n,r in sets.items() if len(r)>=2}
    def same(keys):
        return {names[u] for u,v in keys if names.get(u) in visible and names.get(u)==names.get(v)}
    stages=[('jointly_visible',visible),('whole_source_owner',both(names)),
            ('direct_capture',both(set(u for u,o in obs.items() if o))),
            ('multiple_direct_captures',both(set(u for u,o in obs.items() if len(o)>=2))),
            ('within_certificate_budget',same(checked)),('bidirectional_rgbd',same(ev)),
            ('two_independent_witnesses',same(strong)),
            ('correctly_confirmed',visible.intersection(scored['recovered_names']))]
    return dict(run=directory.name,linked_total=len(scored['recovered_names']),furthest=weak_to_strong(stages),
                counts={k:len(v) for k,v in stages},names={k:sorted(v) for k,v in stages},
                raw_entities=len(entities),direct_comparison_owners=sum(bool(v) for v in obs.values()),
                attempted_entity_pairs=len(checked),single_witness_pairs=len(ev),corroborated_pairs=len(strong))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--compact',action='store_true',help='Regenerate bounded small RGB-D parts on the same images and audit their separate certificate gates.')
    args=p.parse_args()
    print(json.dumps(experiment(args.run,args.compact),indent=2))
