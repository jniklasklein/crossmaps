"""Compare the same two RGB-D witnesses at each capture prefix; truth only grades.

Uses the route-cutoff estimated poses for BOTH arms. Not a live chronological
pose/acceptance replay. Includes the whole candidate competition, not just the
links that survived at route end. Never mutates a stored run.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

from replay_part_links import load_inputs
from collab_object_certificates import object_certificates,separated_witnesses,_peer_disagrees
from score_entities import load_cohort, BACKGROUND
from score_scene_graph import observation_votes,node_names


def audit(path):
    backend,frames,_=load_inputs(path)
    backend.config=dict(backend.config,object_residual_guard=False)
    backend.keyframes={}
    # Bound output by recording counts; no images stored or relabelled.
    events=[]
    for n,f in enumerate(frames,1):
        backend.keyframes[f['id']]=f
        all_objects=backend._entity_evidence()
        candidates={u:e for u,e in all_objects.items() if not e['local_id'].startswith(('floor:','wall:','mask:part:'))}
        audit_rows={}
        for hit in object_certificates(backend,candidates,audit=audit_rows):
            ws=hit['capture_examples']
            pair=tuple(hit['members'])
            events.append((n,pair,[w['frames'] for w in ws],separated_witnesses(ws),audit_rows.get(pair,[])))
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    samples=observation_votes(cohort,frames)
    names={fid:node_names(v) for fid,v in samples.items()}
    retained=defaultdict(set); baseline=defaultdict(set); counts=Counter(); withheld=Counter(); examples=[]
    simple=Counter()
    for n,pair,ws,separated,rates in events:
        pairs=[tuple(names.get(c,{}).get(u) for c,u in zip(fids,pair)) for fids in ws]
        if any(all(t not in (None,BACKGROUND) for t in tags) and tags[0]!=tags[1] for tags in pairs): outcome='different'
        elif all(t not in (None,BACKGROUND) and t==pairs[0][0] for tags in pairs for t in tags):outcome='same'
        else:outcome='unscored'
        baseline[outcome].add(pair); counts[outcome]+=1
        if separated:simple[outcome]+=1
        if not (separated and _peer_disagrees(rates)):retained[outcome].add(pair)
        else:
            withheld[outcome]+=1
            if len(examples)<10 and not any(e['members']==list(pair) and e['outcome']==outcome for e in examples):
                examples.append(dict(prefix=n,members=list(pair),outcome=outcome,witness_names=pairs,peer_coverages=rates))
    return dict(run=path.name,retained_captures=len(frames),scope='direct whole-owner RGB-D certificate, each captured prefix, frozen terminal estimated poses',
                certificate_events=dict(counts),residual_alone_withheld=dict(simple),withheld_events=dict(withheld),
                unique_baseline={k:len(v) for k,v in baseline.items()},
                unique_after_guard={k:len(retained[k]) for k in baseline},
                examples=examples)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path);args=ap.parse_args()
    payload=json.dumps(audit(args.run),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(payload)
    else:print(payload,end='')
