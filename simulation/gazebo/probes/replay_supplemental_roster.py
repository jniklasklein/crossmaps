"""Fixed-capture ablation of the 85-ID supplemental mask roster; no truth in selection.

Compare empty decisions at the exact same saved optimized geometry and source
evidence, not at historical published link states. Keep native/floor/wall/
compact budgets and all confirmation predicates unchanged.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from replay_part_links import load_inputs
from replay_part_groups import fresh_backend,graph
from score_entities import load_cohort
from score_recorded_shared_ids import summarize
from collab_backend import identifier
from collab_membership import delayed_memberships


def supplemental(s,f,membership):
    e=s.get('entity_id')
    if e is None:e=membership.get((f['id'],str(s['local_id'])))
    if isinstance(e,str) and e.startswith('mask:') and not e.startswith('mask:part:'):
        return identifier('entity',f['robot_id'],f['session_id'],e)


def roster(b,frames,membership):
    limit=b.config['max_entities']//3
    rows={}
    # Preserve the control's newest-first ordering for the reserved near-term
    # slots. A source contact plate can only be nominated by observations.
    for f in reversed(frames):
        if not b.submaps[f['submap_id']]['aligned']:continue
        for s in f['surfaces']:
            k=supplemental(s,f,membership)
            if k is None or s['quality']<.3:continue
            d=rows.setdefault(k,dict(source=f['source_id'],frames={},latest=f['stamp_ns']))
            d['frames'][f['id']]=max(d['frames'].get(f['id'],0),float(s['quality']))
    if len(rows)<=limit:return set(rows),dict(available=len(rows),limit=limit)
    chosen=set(list(rows)[:limit//3])
    # A temporal bin is calculated solely from that rover's capture clock.
    # Interleave earlier/later visits and both sources rather than allowing
    # a pile of one-shot callbacks in the final room to consume every slot.
    bins=defaultdict(list)
    for k,d in rows.items():
        if k in chosen:continue
        captures=list(d['frames']);distinct=[]
        for fid in captures:
            if all(b._distinct_views(b.keyframes[fid],b.keyframes[o]) for o in distinct):
                distinct.append(fid)
                if len(distinct)==3:break
        rank=(min(3,len(distinct)),min(5,len(captures)),np.median(list(d['frames'].values())),d['latest'])
        bins[d['source'],int(d['latest']//45e9)].append((rank,k))
    for v in bins.values():v.sort(reverse=True)
    # Visit strongest repeat in every source/time cell before a second one.
    while len(chosen)<limit and bins:
        for key in sorted(bins,key=lambda b:(-bins[b][0][0][0],-bins[b][0][0][1],b)):
            _,k=bins[key].pop(0);chosen.add(k)
            if not bins[key]:del bins[key]
            if len(chosen)==limit:break
    return chosen,dict(available=len(rows),limit=limit)


def experiment(run):
    b,frames,_=load_inputs(run);ids=delayed_memberships(frames)
    selected,notes=roster(b,frames,ids); arms={}; membership={}
    for mode in ('recent','diverse'):
        arm=fresh_backend(b)
        # Filter only admission into _entity_evidence. All actual confirmation
        # passes read the original unaltered source captures and same stored IDs.
        original=arm._entity_evidence
        def choose():
            saved=arm.keyframes
            if mode=='diverse':
                arm.keyframes={fid:dict(f,surfaces=[s for s in f['surfaces']
                    if (u:=supplemental(s,f,ids)) is None or u in selected]) for fid,f in saved.items()}
            try:
                with patch('collab_backend.delayed_memberships',return_value=ids):return original()
            finally:arm.keyframes=saved
        with patch.object(arm,'_entity_evidence',side_effect=choose):arm._update_entities()
        arms[mode]=graph(arm,run.name,mode);membership[mode]=dict(arm.inferred_memberships)
    cohort=load_cohort(run,physical_surfaces=True,include_point_votes=True)
    grades={k:summarize(cohort,g,membership[k],True) for k,g in arms.items()}
    old=set(grades['recent']['furnishings']['recovered_names']);new=set(grades['diverse']['furnishings']['recovered_names'])
    small={k:{j:r[j] for j in ('effective_links','correct_named_links','wrong_links','unscored_links','mixed_endpoint_links','furnishings','architecture')} for k,r in grades.items()}
    return dict(run=run.name,captures=len(frames),frame_hash=hashlib.sha256('\n'.join(sorted(f['id'] for f in frames)).encode()).hexdigest(),
                roster=notes,added=sorted(new-old),lost=sorted(old-new),results=small,
                scope='Empty-link replay, latest saved optimized poses on identical frozen captures, not causal terminal state. No oracle in candidate selection or confirmation.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('Use a new evaluation output')
    value=experiment(a.run)
    with a.output.open('x') as fp:json.dump(value,fp,indent=2,allow_nan=False);fp.write('\n')
