"""Shadow arm: can local agreement identify NEW cross-rover patches?

Two independent local representations must actually occupy the same measured
patch in the same capture. Cross-check all four detector pairings against the
other rover in two distinct viewpoints, and test nearby singleton rivals too.
Only terminal estimated placements and existing effective identity decisions
are inputs. Object-truth geometry is read only after freezing the predictions.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np

from replay_part_links import load_inputs
from score_entities import BACKGROUND, classify, load_cohort, uid
from collab_furnishing_aliases import furnishing_aliases
from collab_compact_links import _candidate, _match
from collab_object_certificates import _observation


def shadow(b,frames,snapshot):
    aliases=furnishing_aliases(frames)
    bank={};index={}
    active={m for e in snapshot['entity_links'] if e.get('state')=='accepted' and all(
        e.get(k) is True for k in ('active','alignment_valid','compatible_current')) for m in e['members']}
    shared={m['id'] for g in snapshot['global_entities'] if len(g['members'])>=2 for m in g['members'] if m['id'] in active}
    for f in frames:
        sub=b.submaps[f['submap_id']]
        if not sub['aligned'] or b.robots[f['robot_id']]!=f['source_id']:continue
        pose=sub['T_world_submap']@f['T_submap_camera'];by=defaultdict(list)
        src=(f['robot_id'],f['session_id'])
        for s in f['surfaces']:
            if s['entity_id'] is None or s['quality']<.3 or s['entity_id'].startswith(('wall:','floor:')):continue
            by[s['entity_id']].append(s)
        for k,ss in by.items():
            key=(*src,k);o=_observation(f,key,ss,pose,min_extent=.045)
            if not o or o['extent']>.8:continue
            o['tone']=np.median(o['cols'],axis=0)
            bank.setdefault(key,{})[f['id']]=o
        index[f['id']]=f
    owners={}
    for row in aliases:
        a,c=[(row['robot_id'],row['session_id'],k) for k in row['local_ids']]
        if not (a in bank and c in bank): continue
        # Even an unscored or ambiguous existing global decision is occupied.
        if any(uid('entity',*k) in shared for k in (a,c)):continue
        views=[(bank[a][fid],bank[c][fid]) for fid in sorted(bank[a].keys()&bank[c].keys())]
        if not any(b._distinct_views(index[x[0]['fid']],index[y[0]['fid']]) for x,y in combinations(views,2)):continue
        owners[(a,c)]=views
    def contact(a,c):
        if a['frame']['feature_space_id']!=c['frame']['feature_space_id'] or not _candidate(a,c):return False
        m=_match(a,c)
        return bool(m and m['overlap']>=.52 and max(m['coverages'])>=.72 and m['dino']>=.82)
    def visits_distinct(left,right):
        return b._distinct_views(index[left['fid']],index[right['fid']])
    positive=[];abstain=Counter()
    for (lk,left),(rk,right) in combinations(owners.items(),2):
        if lk[0][0]==rk[0][0]:continue
        abstain['unshared_cross_source_candidates']+=1
        broad=any(_candidate(a[0],c[0]) for a,c in product(left,right))
        if broad:abstain['pass_coarse_metric_and_appearance']+=1
        pairs=[(a[0],c[0]) for a,c in product(left,right) if all(contact(x,y) for x,y in product(a,c))]
        if pairs:abstain['one_or_more_cross_capture_pairs']+=1
        wins=next(((x,y) for x,y in combinations(pairs,2) if visits_distinct(x[0],y[0]) and visits_distinct(x[1],y[1])),None)
        if not wins:continue
        # A foreign cross-sensor owner with even one complete RGB-D
        # correspondence to this core would make the transfer ambiguous.
        rival=False
        for own,peer,comparisons in ((lk,rk,left),(rk,lk,right)):
            if any(contact(o[0],x) and contact(o[1],x) for k,view in bank.items()
                   if k[:2]==peer[0][:2] and k not in peer for o in comparisons for x in view.values()):
                rival=True;break
        if rival:abstain['competing_owner']+=1;continue
        positive.append(dict(owners=[lk,rk],witnesses=[[l['fid'],r['fid']] for l,r in wins]))
    return positive,list(owners),dict(unshared_two_view_local_groups=len(owners),**abstain)


def evaluate(run):
    b,frames,_=load_inputs(run)
    frozen=json.loads((run/'probe-keyframe-truth.json').read_bytes())['identity_snapshot']
    edges,owners,stats=shadow(b,frames,frozen)
    c=load_cohort(run,physical_surfaces=True,include_point_votes=True)
    votes=defaultdict(Counter);tot=Counter()
    for r in c['rows']:
        k=(r['robot'],r['session'],r['raw_eid']);v,n=c['point_votes'][r['frame'],r['raw_sid']]
        tot[k]+=n;votes[k].update(v)
    labels={keys:[classify(votes[k],tot[k])[0] for k in keys] for keys in owners}
    by_source=defaultdict(set)
    for keys,names in labels.items():
        n=names[0]
        if n and n==names[1] and n!=BACKGROUND and not n.startswith('architecture/'):
            by_source[keys[0][0]].add(n)
    for row in edges:row.update(truth=[labels[k] for k in row['owners']])
    both=sorted(set.intersection(*by_source.values())) if len(by_source)==2 else []
    return dict(run=run.name,captures=len(frames),**stats,
            named_furnishings_with_eligible_unshared_local_groups_on_both_sides=both,edges=edges)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('runs',type=Path,nargs='+')
    args=ap.parse_args()
    print(json.dumps([evaluate(r) for r in args.runs],indent=2,allow_nan=False))
