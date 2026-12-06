"""First-time matching on unused owners: blind shadow only, not a new identity path."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

from replay_part_groups import fresh_backend
from replay_part_links import load_inputs
from collab_object_certificates import object_certificates
from collab_entity_recency import direct_entity_contradiction
from score_entities import load_cohort
from score_scene_graph import observation_votes, node_names
from score_owner_conversion import trusted


def retained_pairs(arm):
    groups={m['id']:g['id'] for g in arm._entity_cache for m in g['members'] if len(g['members'])>1}
    return {tuple(sorted(e['members'])) for e in arm.entity_links.values() if
            e.get('active') and e.get('compatible_current') and e.get('alignment_valid') and
            all(m in groups for m in e['members']) and len({groups[m] for m in e['members']})==1}


def eligible(proofs, occupied, pool):
    # All candidates, including occupied rivals, participate in the geometric competition.
    # Do NOT remove a winning occupied neighbor and take its runner-up.
    return {tuple(sorted(p['members'])) for p in proofs if occupied.isdisjoint(p['members']) and
            not direct_entity_contradiction(*(pool[m].get('recent_support') for m in p['members']))}


def overlap_window(arm,pool):
    """Alternative five views per owner: reserve the newest, then prefer distinct
    viewpoints the peer actually had a chance to see. Frame selection only.
    """
    from collab_backend import identifier
    rows=[];by_owner=defaultdict(list)
    for f in reversed(list(arm.keyframes.values())):
        sub=arm.submaps[f['submap_id']]
        if not sub['aligned'] or arm.robots.get(f['robot_id'])!=f['source_id']:continue
        t=sub['T_world_submap']@f['T_submap_camera']
        rows.append((f['id'],f['robot_id'],t[:3,3],t[:3,2]))
        for raw in {s['entity_id'] for s in f['surfaces'] if s['entity_id'] is not None and s['quality']>=.3}:
            owner=identifier('entity',f['robot_id'],f['session_id'],raw)
            if owner in pool:by_owner[owner].append(f['id'])
    priority={fid:min((np.linalg.norm(pos-q)+1.-np.clip(axis@z,-1,1)
                        for _,robot,q,z in rows if robot!=r),default=float('inf'))
              for fid,r,pos,axis in rows}
    out={}
    for owner,e in pool.items():
        ids=by_owner[owner]
        if len(ids)<=5:
            out[owner]=dict(e,frames=ids)
            continue
        chosen=[ids[0]]
        ordered=sorted(ids[1:],key=priority.__getitem__)
        for f in ordered:
            if all(arm._distinct_views(arm.keyframes[f],arm.keyframes[g]) for g in chosen):chosen.append(f)
            if len(chosen)==5:break
        chosen.extend(f for f in ordered if f not in chosen and len(chosen)<5)
        out[owner]=dict(e,frames=chosen)
    return out


def evaluate(path):
    seed,frames,_=load_inputs(path)
    base=fresh_backend(seed);base._update_entities()
    direct=retained_pairs(base)
    occupied={m for pair in direct for m in pair}
    out={}
    for mode,cfg in [('memory',dict(entity_view_diversity=True)),('overflow',dict(max_entities=512)),
                     ('overlap_window',dict(entity_view_diversity=True))]:
        arm=fresh_backend(seed);arm.config=dict(seed.config,**cfg)
        bank=arm._entity_evidence()
        pool={k:e for k,e in bank.items() if not e['local_id'].startswith(('mask:part:','wall:','floor:'))}
        if mode=='overlap_window':pool=overlap_window(arm,pool)
        out[mode]=eligible(object_certificates(arm,pool),occupied,pool)
    # Only now open truth. Multiple owners for one instance do not multiply recovery.
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    votes=defaultdict(Counter)
    for row in observation_votes(cohort, frames).values():
        for u,n in node_names(row).items(): votes[u][n]+=1
    names={u:trusted(v) for u,v in votes.items()}
    already={names[u] for u,v in direct if names.get(u) and names[u]==names.get(v)}
    report={}
    for mode,pairs in out.items():
        found=set();uns=0;wrong=[];correct=0
        for u,v in sorted(pairs):
            l,r=names.get(u),names.get(v)
            if l is None or r is None:uns+=1
            elif l!=r:wrong.append([l,r])
            else:correct+=1;found.add(l)
        report[mode]=dict(edges=len(pairs),coherent_named=correct,wrong=wrong,unscored=uns,
                          new_named_instances=sorted(found-already),already_named_instances=sorted(found&already))
    return dict(run=path.name,captures=len(frames),controls='Same frozen estimated poses and empty native ledger. Additional direct, previously unoccupied RGB-D endpoint pairs only. Terminal diagnostic, no guarantee over time, verdict excludes unknowns.',
                result=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    value=json.dumps(evaluate(a.run.resolve()),indent=2,allow_nan=False)+'\n'
    with a.output.open('x') as out:out.write(value)
