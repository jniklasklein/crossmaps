"""Separate recorded late-link gaps from repeatable witness failures in a fixed-pose prefix replay."""
import argparse,json
from pathlib import Path
from unittest.mock import patch
from itertools import product
from replay_part_links import load_inputs
import collab_object_certificates as cert
from collab_entity_recency import direct_entity_contradiction

def run(d,lid,start,ledger=False):
    b,frames,_=load_inputs(d)
    frozen=json.loads((d/'probe-keyframe-truth.json').read_bytes())
    row=next(e for e in frozen['identity_snapshot']['entity_links'] if e['id']==lid)
    u,v=sorted(row['members'])
    h=json.loads((d/'probe-estimator-cutoff.json').read_bytes())['native_owner_history']['steps']
    seen={}; history={}
    for fid,updates in h:seen.update(updates);history[fid]=[seen.get(x) for x in (u,v)]
    out=[]
    for k in range(start,len(frames)+1):
        b.keyframes={f['id']:f for f in frames[:k]}
        pool={i:e for i,e in b._entity_evidence().items() if not e['local_id'].startswith(('floor:','wall:','mask:part:'))}
        storage={}
        broad=cert._budgeted_pairs
        def audit(captures,entities,budget):
            storage['banks']=[[x['fid'] for x in captures.get(i,[])] for i in (u,v)]
            pairs=[cert._matches(a,c) for a,c in product(captures.get(u,[]),captures.get(v,[]))]
            hs=sorted((x for x in pairs if x is not None),key=lambda x:(-x['score'],x['frames']))
            w=cert._independent_witness(hs,b)
            storage['passing_all_combinations']=len(hs)
            storage['independent_pair_if_all_evaluated']=[x['frames'] for x in w] if w else []
            attempts=0
            for a,c in broad(captures,entities,budget):
                if (a['uid'],c['uid'])==(u,v): attempts+=1
                yield a,c
            storage['capture_pairs_scheduled']=attempts
        with patch.object(cert,'_budgeted_pairs',audit):p=cert.object_certificates(b,pool)
        accepted=any(e['members']==[u,v] for e in p)
        unbounded=None
        if not accepted:
            unbounded=any(e['members']==[u,v] for e in cert.object_certificates(b,pool,pair_budget=5000))
        if ledger:
            storage['separated_recent_support']=direct_entity_contradiction(pool[u].get('recent_support'),pool[v].get('recent_support'))
            b._update_entities()
            link=b.entity_links.get(lid,{})
            storage['fixed_pose_ledger']=dict(active=link.get('active'),compatible=link.get('compatible_current'),
                reason=link.get('reason'),peers={m:[e['id'] for e in b.entity_links.values()
                if m in e['members'] and e.get('active') and e.get('compatible_current')] for m in (u,v)})
        out.append(dict(prefix=k,capture=frames[k-1]['id'],recorded=history[frames[k-1]['id']],default_certificate=accepted,
                        enlarged_budget_certificate=unbounded,**storage))
    return dict(run=d.name,link=lid,members=[u,v],scope='Recorded assignments; diagnostics use frozen terminal poses, no historical per-tick camera pose guarantee.',
                prefixes=out)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('link');p.add_argument('--start',type=int,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--ledger',action='store_true',help='also rebuild complete link decisions from the first inspected prefix')
    a=p.parse_args();result=json.dumps(run(a.run,a.link,a.start,a.ledger),allow_nan=False,indent=2)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(result)
    else:print(result,end='')
