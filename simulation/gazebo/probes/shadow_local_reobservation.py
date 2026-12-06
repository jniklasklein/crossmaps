"""Causally recover an existing local owner from a newly unassigned source segment.

Shadow only. Each source acts alone; no peer, optimized shared pose, label or
later frame may influence a prediction. Do not feed recoveries back as proof.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from replay_part_links import load_inputs
from score_entities import BACKGROUND, classify, load_cohort, uid
from score_scene_graph import observation_votes,node_names
from collab_object_certificates import _observation
from collab_compact_links import _candidate,_match


def observation(f,k,ss):
    o=_observation(f,k,ss,f['T_local_camera'],min_extent=.045)
    if o and o['extent']<=.85:o['tone']=np.median(o['cols'],axis=0);return o


def predict(frames):
    banks={};out=[];counts=Counter()
    for f in frames:
        source=(f['robot_id'],f['session_id'],f['feature_space_id'])
        history=banks.setdefault(source,{});now=f['stamp_ns']
        for u in list(history):
            history[u]=[o for o in history[u] if 0<now-o['frame']['stamp_ns']<=30e9]
            if not history[u]:del history[u]
        assigned=defaultdict(list);missing=[]
        for s in f['surfaces']:
            u=s['entity_id']
            if u is None:missing.append(s);continue
            if not str(u).startswith(('floor:','wall:')):assigned[str(u)].append(s)
        incumbents={u:observation(f,u,ss) for u,ss in assigned.items()}
        proposals=[]
        for s in missing:
            sid=str(s['local_id']);counts['unassigned_segments']+=1
            if s['quality']<.3:continue
            cur=observation(f,sid,[s])
            if not cur:continue
            counts['measurable_compact']+=1
            # Never relabel a region already covered by a native owner in the
            # current image. Projected geometry, not semantic similarity alone.
            if any(o and _candidate(cur,o) and _match(cur,o) for o in incumbents.values()):continue
            options=[]
            for u,rows in history.items():
                if u in assigned:continue
                strong=[]
                for o in rows:
                    if not _candidate(cur,o):continue
                    hit=_match(cur,o)
                    if hit and hit['dino']>=.83 and min(hit['coverages'])>=.52 and max(hit['coverages'])>=.7:
                        strong.append((hit['score'],o))
                pairs=[(min(a[0],b[0]),a[1]['fid'],b[1]['fid']) for a,b in combinations(strong,2)
                       if abs(a[1]['frame']['stamp_ns']-b[1]['frame']['stamp_ns'])>=.5e9]
                if pairs:options.append((max(pairs),u))
            for hit,u in options:proposals.append((hit[0],u,sid,hit[1:]))
        for score,u,sid,wit in proposals:
            if any((v==u or j==sid) and (u,sid)!=(v,j) and score<t+.09 for t,v,j,_ in proposals):continue
            out.append((source[:2],f['id'],sid,u,wit))
        for u,o in incumbents.items():
            if o:history[u]=(history.get(u,[])+[o])[-5:]
            else:history.pop(u,None)
    return out,counts


def evaluate(path):
    _,frames,late=load_inputs(path)
    guesses,counts=predict(frames)
    c=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    samples=observation_votes(c,frames); rows={(r['frame'],r['raw_sid']):r for r in c['rows']}
    outcomes=Counter();examples=[]
    for (r,session),fid,sid,u,wit in guesses:
        names=[node_names(samples.get(t,{})).get(uid('entity',r,session,u)) for t in wit]
        target=rows[fid,sid]['truth']
        judged=('ungraded' if None in [target,*names] or len(set(names))!=1 else
                'different' if names[0]!=target else 'background' if target==BACKGROUND else 'correct')
        outcomes[judged]+=1
        examples.append(dict(robot=r,capture=fid,segment=sid,owner=u,prior_witness_frames=wit,
                             witness_labels=names,current_label=target,outcome=judged,
                             also_backfilled_later=late.get((fid,sid))==u))
    return dict(schema=1,run=path.name,captures=len(frames),counts=counts,proposed=len(guesses),
                judgments=outcomes,examples=examples)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);cli.add_argument('--output',type=Path)
    a=cli.parse_args()
    if a.output and '.runtime' in a.output.resolve().parts:cli.error('Output must be outside recording storage')
    r=evaluate(a.run)
    if a.output:
        with a.output.open('x') as out:json.dump(r,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps({k:v for k,v in r.items() if k!='examples'},indent=2))
