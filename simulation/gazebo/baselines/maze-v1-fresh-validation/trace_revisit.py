"""Align actual, recorded membership changes to preselected return views. No rematching.

Input is one original scored simulator run. A missing active group does not on
its own say *why* the estimator withdrew it; do not infer contradictory evidence
from a gap in this ledger.
"""
import argparse
import hashlib
import json
from pathlib import Path


def trace(run):
    raw=(run/'probe-estimator-cutoff.json').read_bytes()
    cutoff=json.loads(raw)
    grade=json.loads((run/'scene-graph-evaluation.json').read_bytes())
    if hashlib.sha256(raw).hexdigest()!=grade['cutoff_sha256'] or not(run.name==cutoff['run_id']==grade['run_id']):
        raise ValueError('Wrong frozen decision ledger')
    hist=cutoff.get('scene_owner_history')
    if not hist or grade.get('actual_scene_shared_at_capture') is None:
        raise ValueError('A complete capture-time scene roster is required')
    ordered=[fid for fid,_ in hist['steps']]
    if len(set(ordered))!=len(ordered) or set(ordered)!=set(cutoff['frames']):
        raise ValueError('Incomplete or ambiguous capture history')
    output={}
    for name,case in grade['atrium_revisit']['targets'].items():
        if not case['qualified_both']: continue
        old=case['shared_retention']['actual_scene_graph']
        tags={x[which]:f'{source}:{which}' for source,x in case['by_source'].items() for which in ('before','after')}
        for gid in old['before_shared_ids']:
            roster=set();timeline=[];ever=False;withdrawals=0;restorations=0;first_members=None
            for i,(fid,changes) in enumerate(hist['steps'],1):
                before=roster.copy()
                for member,chosen in changes:
                    if chosen==gid:roster.add(member)
                    else:roster.discard(member)
                if roster!=before or fid in tags:
                    on=bool(roster)
                    if not on and before:withdrawals+=1
                    if on and not before and ever:restorations+=1
                    if first_members is None and on:first_members=sorted(roster)
                    timeline.append({'arrival':i,'capture':fid,'capture_stamp_ns':str(cutoff['frames'][fid][2]),
                        'view':tags.get(fid),'active_members':sorted(roster)})
                    ever|=on
            output[name+':'+gid]=dict(shared_id=gid,selected_state=old['state'],
                raw_local={r:x['raw_local'] for r,x in case['by_source'].items()}, withdrawals=withdrawals,
                reinstatements=restorations,terminal_same_members=(sorted(roster)==first_members),timeline=timeline)
    return dict(run=run.name,cutoff_sha256=grade['cutoff_sha256'],
        scope='GT independently selected visits and identified the correct initial ID; timeline uses recorded scene roster only. Not a cause code.',
        qualified_but_never_shared_before=[k for k,v in grade['atrium_revisit']['targets'].items() if v['qualified_both']
            and not v['shared_retention']['actual_scene_graph']['before_shared_ids']],initial_common_ids=output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path)
    a=ap.parse_args();payload=json.dumps(trace(a.run),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(payload)
    else:print(payload,end='')
