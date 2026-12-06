"""Prefix-only sensitivity of the preregistered existing-parent/temporary-track rule.

No fresh DINO, copied truth, or later track observations in predictions. Compares
against the actual pooled rule (not pooling already expanded source identities).
All poses use the same estimated checkpoint solution. This is not a live run.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from replay_part_links import (APP, POLICY, assignment_index, audit_points, augment_baseline, compare_arms,
                               delayed_memberships, exact_capture_support, load_inputs, load_cohort, result_of,
                               snapshot_for_parts, witness_purity)
from replay_part_links_timeline import active_edges
from collab_part_tracklets import tracklet_overrides


def predict(b,frames,run):
    base=delayed_memberships(frames)
    tracks=tracklet_overrides(frames,base)
    effective=assignment_index(frames,base)
    if any(effective[k] is not None for k in tracks):
        raise ValueError('Temporary track would replace a source owner')
    expanded={**base,**tracks}
    src=compare_arms(b,frames,base,run,('baseline',))['baseline']['snapshot']
    if not tracks:return base,src,{}
    arms=compare_arms(b,frames,expanded,run,('baseline','anchor','additive'))
    # Same extraction as archived replay_part_extensions.py / known_anchor,
    # externally checked at the final prefix against that frozen report.
    owners=assignment_index(frames,expanded)
    seeds={owners[k] for k in tracks}
    candidates=[e for e in arms['additive']['snapshot']['entity_links'] if len(seeds.intersection(e['members']))==1]
    edges=augment_baseline(src,dict(entity_links=candidates))
    scoped=seeds.intersection(m for e in edges for m in e['members'])
    restricted={**base,**{k:v for k,v in tracks.items() if owners[k] in scoped}}
    h=snapshot_for_parts(run,'cross_supported',edges,frames,restricted)
    return base,src,dict(snapshot=h,ids=restricted)


def compact(snapshot):
    active=dict(active_edges(snapshot))
    return dict(entity_links=[e for e in snapshot['entity_links'] if e['id'] in active])


def timeline(sim_dir,terminal_report=None,step=1):
    if not 1<=step<=128:raise ValueError('Invalid step')
    b,frames,_=load_inputs(sim_dir); run=Path(sim_dir).name
    decisions=[]
    for n in sorted({*range(1,len(frames)+1,step),len(frames)}):
        seen=frames[:n]
        base,src,known=predict(b,seen,run)
        decisions.append((n,dict(baseline=(assignment_index(seen,base),compact(src)),
                   known_anchor=(assignment_index(seen,known.get('ids',base)),compact(known.get('snapshot',src))))))
    # All classification, including point-level mixed-neighbor auditing, occurs after predictions.
    cohort=load_cohort(sim_dir)
    points=audit_points(sim_dir,frames,{(n,k):dict(snapshot=g) for n,d in decisions for k,(_,g) in d.items()})
    by_mode=defaultdict(dict); trace=defaultdict(lambda:defaultdict(list)); fingerprint=None
    for n,d in decisions:
        for mode,(owners,g) in d.items():
            votes=defaultdict(Counter)
            for r in cohort['rows']:
                eid=owners.get((r['frame'],r['raw_sid']))
                if eid and r['truth'] is not None:votes[eid][r['truth']]+=1
            def majority(key):
                v=votes[key]
                return v.most_common(1)[0][0] if v and v.most_common(1)[0][1]>=POLICY['min_majority']*sum(v.values()) else None
            events=[]
            for edge in g['entity_links']:
                left,right=map(majority,edge['members']); category=result_of(left,right)
                audit=witness_purity(edge,points)
                spills=[]; unknown=[]
                for i,end in enumerate(audit['endpoints']):
                    if end['neighbor_spill']:spills.append(dict(member=edge['members'][i],votes=end['known_votes']))
                    if not end['labeled_points']:unknown.append(i)
                row=dict(link=edge['id'],truth=[left,right],outcome=category,
                         neighbor_spill=bool(spills),unobserved=bool(unknown))
                events.append(row)
                if spills:row['mixed_points']=spills
                if category=='different' or spills:trace[mode][edge['id']].append(dict(prefix=n,**row))
            by_mode[mode][n]=events
    terminal={}; summaries={}
    for mode,rows in by_mode.items():
        def total(fn):
            return len({e['link'] for es in rows.values() for e in es if fn(e)})
        first={}
        for n,edges in rows.items():
            for e in edges:
                if e['outcome']=='same_object':first.setdefault(e['truth'][0],n)
        last=rows[len(frames)]
        terminal[mode]=dict(unique_names=sorted({e['truth'][0] for e in last if e['outcome']=='same_object'}),
                            correct=sum(e['outcome']=='same_object' for e in last),
                            wrong=sum(e['outcome']=='different' for e in last),
                            spill=sum(e['neighbor_spill'] for e in last))
        summaries[mode]=dict(first_observed_object_prefix=first,
              distinct_edges_ever={c:total(lambda e:e['outcome']==c) for c in ('same_object','different','structure_only','unscored')},
              distinct_links_ever_neighbor_spill=total(lambda e:e['neighbor_spill']),
              distinct_links_ever_unobserved=total(lambda e:e['unobserved']),
              prefixes_with_wrong_parent=sum(any(e['outcome']=='different' for e in es) for es in rows.values()),
              prefixes_with_neighbor_spill=sum(any(e['neighbor_spill'] for e in es) for es in rows.values()))
    if terminal_report:
        original=json.loads(Path(terminal_report).read_bytes())
        if original['run_id']!=run or original['frames']!=len(frames):raise ValueError('Wrong terminal reference')
        for mode,arm in [('baseline','unchanged/baseline'),('known_anchor','tracklets/known_anchor')]:
            r=original['arms'][arm]; a=r['accepted']
            expected=dict(unique_names=a['recovered_names'],correct=a['correct_links'],wrong=a['wrong_links'],
                          spill=sum(e['effective'] and e['witness_neighbor_spill'] for e in r['links']))
            if terminal[mode]!=expected:raise ValueError(f'Terminal mismatch in {mode}: {terminal[mode]} vs {expected}')
        fingerprint=hashlib.sha256(Path(terminal_report).read_bytes()).hexdigest()
    return dict(run=run,step=step,checkpoints=len(decisions),terminal=terminal,summary=summaries,
                terminal_reference_sha256=fingerprint,
                inputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [Path(__file__),APP/'collab_part_tracklets.py',APP/'collab_part_links.py',APP/'collab_anchor_parts.py']},
                flagged_events={k:v for k,v in trace.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim_dir',type=Path);p.add_argument('--step',type=int,default=1)
    p.add_argument('--terminal-report',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args(); out=json.dumps(timeline(args.sim_dir,args.terminal_report,args.step),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(out)
    else:print(out,end='')
