"""Paired owner-competition replay: identical recorded captures, terminal estimated poses.

The legacy arm makes occupied native endpoints absolute; the change arm allows
only the production reverified incumbent exception. Each ledger starts empty;
--start N cold-starts at N-1 already retained captures, not at recording time.
Gazebo labels score outputs AFTER both passes, never an estimator input.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from replay_part_groups import fresh_backend, graph
from replay_part_links import load_inputs
from score_recorded_shared_ids import endpoint_votes, load_cohort, score_cohort


def arm(seed,frames,start,legacy):
    b=fresh_backend(seed)
    b._scene_floor_cache=b._scene_furnishing_cache=None
    states=[];groups={}
    with patch('collab_backend.reverified_incumbent',return_value=False) if legacy else nullcontext():
        for n in range(start,len(frames)+1):
            b.keyframes={f['id']:f for f in frames[:n]}
            b._update_entities()
            groups={m['id']:g['id'] for g in b._entity_cache if len(g['members'])>1 for m in g['members']}
            states.append({l['id']:(groups[l['members'][0]],tuple(l['members'])) for l in b.entity_links.values()
                if l.get('active') and l.get('compatible_current') and l.get('alignment_valid')
                and groups.get(l['members'][0]) and groups[l['members'][0]]==groups.get(l['members'][1])})
    return states,graph(b,'unused','native-priority' if legacy else 'reverified-incumbent'),dict(b.inferred_memberships)


def replay(run,start=1):
    b,frames,_=load_inputs(run)
    if not 1<=start<=len(frames):raise ValueError('Start outside scored captures')
    before,s0,d0=arm(b,frames,start,True)
    after,s1,d1=arm(b,frames,start,False)
    if d0!=d1:raise RuntimeError('Local owner assignment changed between arms')
    c=load_cohort(run,physical_surfaces=True,include_point_votes=True)
    votes=endpoint_votes(c,c['rows'],d0)
    changes=[]
    for i,(l,r) in enumerate(zip(before,after),start):
        diff=set(l.items())^set(r.items())
        if diff:
            changes.append(dict(prefix=i,removed=sorted(k for k in l if l[k]!=r.get(k)),
                                added=sorted(k for k in r if r[k]!=l.get(k))))
    terminals=[]
    for g,d in ((s0,d0),(s1,d1)):
        g['run_id']=run.name
        out=score_cohort(c,entity_ids=d,identity_snapshot=g)['collaborative']
        terminals.append({k:out[k] for k in ('effective_links','correct_links','wrong_links','unscored_links',
                                              'structure_only_links','recovered_shared_visible_objects','shared_visible_objects')})
    affected={k for row in changes for k in row['added']+row['removed']}
    owners={m for s in (*before,*after) for k,(gid,ms) in s.items() if k in affected for m in ms}
    detail={m:dict(votes[m].most_common()) for m in sorted(owners)}
    return dict(run=run.name,start=start,captures=len(frames),
                digest=hashlib.sha256('\n'.join(f['id'] for f in frames).encode()).hexdigest(),
                changed_prefixes=changes,changed_owner_known_votes=detail,
                terminal_native_priority=terminals[0],terminal_reverified_incumbent=terminals[1])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--start',type=int,default=1);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):
        p.error('Choose a new report file outside recording storage')
    report=json.dumps(replay(a.run,a.start),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(report)
    else:print(report,end='')
