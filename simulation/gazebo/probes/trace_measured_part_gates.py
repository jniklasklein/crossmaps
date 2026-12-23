"""Explain compact/registered part vetoes in a cold terminal whole-maze solve.

The actual matcher sees only the usual estimated poses, RGB-D and descriptors.
Gazebo names join immutable capture/owner keys strictly after prediction.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from preassign_shared import predict,capture_votes
from collab_config import load_config
from collab_shared_ids import effective_shared_roster
import collab_compact_links as compact
import collab_registered_links as registered


def tracer(func,fields,snapshot):
    def wrap(*args,**kw):
        def watch(frame,event,arg):
            if frame.f_code==func.__code__:
                if event=='call':frame.f_trace_lines=False
                if event=='return':snapshot.update({k:frame.f_locals[k] for k in fields if k in frame.f_locals})
                return watch
        prior=sys.gettrace();sys.settrace(watch)
        try:return func(*args,**kw)
        finally:sys.settrace(prior)
    return wrap


def run(clip,inputs,config,targets):
    m=json.loads((clip/'manifest.json').read_bytes()); cfg=load_config(config)['backend'].copy();cfg['encounter_local_constraints']=True
    b,_,heads,_,_=predict(clip,{'robots':m['robots']},inputs,cfg)
    def groups():return sorted((g['id'],tuple(sorted(x['id'] for x in g['members']))) for g in effective_shared_roster(
        b.scene_inputs(),{k:b.sessions[v]['session_id'] for k,v in b.robots.items()}))
    before=groups(); g={};h={}
    keys='entities seen captures blocked cost ev witness winner result'.split()
    held='by_uid by_frame loops veto support rivals'.split()
    with patch.object(compact,'compact_certificates',tracer(compact.compact_certificates,keys,g)),patch.object(
            registered,'registered_certificates',tracer(registered.registered_certificates,held,h)):
        b._update_entities()
    if groups()!=before:raise ValueError('Terminal diagnostic revisit changed effective decisions')
    names={int(k):v for k,v in m['evaluation']['instances'].items()}; owner=defaultdict(Counter)
    for head in heads:
        fid=head['id']
        if fid not in b.keyframes:continue
        with np.load(clip/'evaluation'/head['rel'],allow_pickle=False) as oracle:
            _,votes=capture_votes(b.keyframes[fid],oracle['labels'],names,m['evaluation']['stride'])
        for u,n in votes.items():
            if n is not None:owner[u][n]+=1
    out={}
    for n in targets:
        local={k:e for k,e in g['entities'].items() if owner[k][n] and owner[k][n]>=.7*sum(owner[k].values())}
        bysrc={r:[k for k,e in local.items() if e['robot_id']==r] for r in ('rover_a','rover_b')}
        members={k:dict(robot=e['robot_id'],local_id=e['local_id'],named_target=owner[k][n],named_total=sum(owner[k].values()),
            capture_window=len(e['frames']),explicitly_occupied=k in g['seen'],overlaps_existing_claim=k in g['blocked'],
            compact_eligible_views=len(g['captures'].get(k,())),registered_eligible_views=len(h.get('by_uid',{}).get(k,()))) for k,e in local.items()}
        stages=Counter();examples=[]
        for a,b0 in product(*bysrc.values()):
            ids=tuple(sorted((a,b0)))
            if not any(local[k]['local_id'].startswith('mask:') for k in ids):continue
            match=g['ev'].get(ids,());candidates=g['cost'].get(ids,0)
            stage=('both_members_eligible' if all(k in g['captures'] for k in ids) else 'insufficient_compact_capture_support')
            if any(k in g['seen'] for k in ids):stage='already_occupied'
            elif any(k in g['blocked'] for k in ids):stage='overlaps_occupied_geometry'
            elif stage=='both_members_eligible':
                stage='no_spatial_appearance_candidate' if not candidates else 'no_photo_depth_match' if not match else (
                    'no_independent_matching_pair' if ids not in g['witness'] else 'not_unique_on_both' if not all(g['winner'].get(k)==ids for k in ids)
                    else 'has_unique_certificate')
            stages[stage]+=1
            # Use estimated-frame centroids here, not oracle alignment.
            rows=[g['captures'].get(k,[]) for k in ids]
            close=min((np.linalg.norm(x['center']-y['center']) for x,y in product(*rows)),default=None)
            registered_geometry=h.get('by_uid',{})
            usable=[registered_geometry.get(k,()) for k in ids]
            together={frozenset((x['fid'],y['fid'])) for x,y in product(*usable)}
            supported=sum(frozenset((edge['source_frame'],edge['target_frame'])) in together for edge in h.get('loops',()))
            examples.append(dict(local_ids=[local[k]['local_id'] for k in ids],stage=stage,
                candidate_pairs=candidates,matching_pairs=len(match),minimum_estimated_center_distance_m=None if close is None else float(close),
                registered_active_loop_pairs=supported,registered_support_for_pair=ids in h.get('support',{})))
        out[n]=dict(tracks=list(members.values()),compact_gates=dict(stages),pairs=examples)
    return dict(scope='terminal, estimate-only production compact and registered gates on a repeated identical solve; labels only after graph freeze',
                retained=len(b.keyframes),targets=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('clip','inputs','config','out'):p.add_argument(s,type=Path)
    p.add_argument('--target',action='append',required=True)
    args=p.parse_args()
    d=run(args.clip,args.inputs,args.config,args.target)
    with args.out.open('x') as out:json.dump(d,out,allow_nan=False,indent=2)
