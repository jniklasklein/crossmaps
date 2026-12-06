"""Paired, fixed-capture audit of source-local identity reunions (GT for scoring only)."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

from replay_part_links import load_inputs
from score_entities import BACKGROUND, association, classify, load_cohort, uid
from collab_furnishing_aliases import furnishing_aliases


def evaluate(run):
    _,frames,_=load_inputs(run)
    predictions=furnishing_aliases(frames)
    # No model or simulator labels were read by furnishing_aliases.
    c=load_cohort(run,physical_surfaces=True,include_point_votes=True)
    votes=defaultdict(Counter); samples=Counter()
    gt_rows=[]; alias={}
    for r in c['rows']:
        if r['raw_eid'] is None:continue
        key=(r['robot'],r['session'],str(r['raw_eid']))
        vs,n=c['point_votes'][r['frame'],r['raw_sid']]
        votes[key].update(vs);samples[key]+=n
    snap=c['terminal_snapshot']
    active={m for e in snap['entity_links'] if e.get('state')=='accepted' and
            all(e.get(k) is True for k in ('active','alignment_valid','compatible_current'))
            for m in e['members']}
    groups={m['id']:g['id'] for g in snap['global_entities'] for m in g['members'] if m['id'] in active}
    outcomes=Counter();details=[]
    for p in predictions:
        keys=[(p['robot_id'],p['session_id'],l) for l in p['local_ids']]
        for k in keys:alias[k]=(*k[:2],p['canonical_local_id'])
        labels=[classify(votes[k],samples[k])[0] for k in keys]
        outcome=('unscored' if None in labels else 'wrong' if len(set(labels))!=1 else
                 'background' if labels[0]==BACKGROUND else 'architecture' if labels[0].startswith('architecture/')
                 else 'same_furnishing')
        outcomes[outcome]+=1
        original=[groups.get(uid('entity',*k)) for k in keys]
        details.append(dict(**p,labels=labels,outcome=outcome,confirmed_groups=original,
                            votes=[dict(votes[k].most_common(3)) for k in keys]))
    # Changed cross-capture pair counts, not multiple raw segments in a
    # single shot or total recovered instance names. Compare within session.
    for r in c['rows']:
        label=r['truth']
        if not label or label==BACKGROUND or label.startswith('architecture/'):continue
        k=(r['robot'],r['session'],str(r['raw_eid'])) if r['raw_eid'] is not None else None
        gt_rows.append(dict(r,original=k,canonical=alias.get(k,k)))
    ablation={}
    for field in ('original','canonical'):
        scores=[association([r for r in gt_rows if r['robot']==robot],field) for robot in c['visibility']]
        ablation[field]={k:sum(r[k] for r in scores) for k in ('correct_pairs','predicted_same_pairs','true_same_pairs')}
    return dict(run=run.name,captures=len(frames),counts=outcomes,local_furnishing_pairs=ablation,
                additional_shared_source_members=sum(row['confirmed_groups'].count(None)==1 for row in details),
                approvals=details)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path)
    a=ap.parse_args();r=evaluate(a.run)
    if a.output:
        if '.runtime' in a.output.resolve().parts:ap.error('Choose an output outside recording storage')
        with a.output.open('x') as out:json.dump(r,out,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in r.items() if k!='approvals'},indent=2))
