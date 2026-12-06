"""Check interim *current eligibility*, not just final entity accuracy.

Recompute each matching rule from scratch at capture prefixes. This is not
online timing: the common estimated map poses still come from the checkpoint.
No post-prefix IDs, descriptors, evidence or oracle labels enter predictions.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from replay_part_links import assignment_index, compare_arms, delayed_memberships, load_inputs, result_of, load_cohort, POLICY


def active_edges(snapshot):
    groups={m['id']:g['id'] for g in snapshot['global_entities'] for m in g['members']}
    return [(e['id'],tuple(e['members'])) for e in snapshot['entity_links']
            if e.get('active') and e.get('compatible_current') and e.get('alignment_valid')
            and e['members'][0] in groups and groups[e['members'][0]]==groups.get(e['members'][1])]


def timeline(sim_dir,step=5,modes=('baseline','symmetric','anchor','additive')):
    if not 1<=step<=128:raise ValueError('Step must be between 1 and 128')
    b,frames,_=load_inputs(sim_dir)
    # Keep predictions + effective IDs separate from labels until the end.
    decisions=[]
    for n in sorted({*range(1,len(frames)+1,step),len(frames)}):
        seen=frames[:n]; ids=delayed_memberships(seen)
        arms=compare_arms(b,seen,ids,Path(sim_dir).name,modes)
        owners=assignment_index(seen,ids)
        decisions.append((n,owners,{k:active_edges(v['snapshot']) for k,v in arms.items()}))
    cohort=load_cohort(sim_dir)
    scores=defaultdict(dict); ever=defaultdict(lambda:defaultdict(set)); bad=defaultdict(list)
    for n,owners,arms in decisions:
        by_parent=defaultdict(Counter)
        for row in cohort['rows']:
            eid=owners.get((row['frame'],row['raw_sid']))
            if eid is not None and row['truth'] is not None:by_parent[eid][row['truth']]+=1
        def top(key):
            v=by_parent[key]
            return v.most_common(1)[0][0] if v and v.most_common(1)[0][1]>=POLICY['min_majority']*sum(v.values()) else None
        for mode,edges in arms.items():
            counts=Counter()
            for edge,pair in edges:
                a,c=map(top,pair); cls=result_of(a,c)
                counts[cls]+=1
                ever[mode][cls].add(edge)
                if cls=='different':bad[mode].append(dict(prefix=n,link=edge,truth=[a,c]))
            scores[mode][n]=dict(counts)
    return dict(run=cohort['run_id'],step=step,checkpoints=len(decisions),
                scope='fresh eligibility, frozen poses, past captures and parent labels only; not event persistence',
                first_prefix=decisions[0][0],last_prefix=len(frames),
                scorer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                modes={mode:dict(ever_distinct_edges={c:len(ever[mode][c]) for c in ('same_object','different','structure_only','unscored')},
                    by_prefix=scores[mode],wrong=bad[mode]) for mode in modes})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--step',type=int,default=5);p.add_argument('--output',type=Path)
    args=p.parse_args(); result=json.dumps(timeline(args.run,args.step),allow_nan=False,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(result)
    else:print(result,end='')
