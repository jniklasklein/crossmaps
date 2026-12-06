"""Chronological shadow: can a compact native track be reacquired after a gap?

An old owner's track must have disappeared before the new owner's birth;
one-sided viewpoint evidence counts only with reciprocal depth/color on real
surface interiors and two separate geometrically and visually distinct old
captures. Historical IDs never change retroactively. No link is made if more
than one predecessor fits or a co-visible owner also claims the older surface.
"""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import argparse,json
import numpy as np

from replay_part_links import load_inputs
from collab_object_certificates import _observation,_matches
from collab_compact_links import _candidate,_match
from score_entities import classify,load_cohort,uid
from score_scene_graph import observation_votes,online_score,node_names


def match(a,b):
    m=_matches(a,b)
    return (m and m['dino']>=.80 and m['overlap']>=.45 and max(m['coverages'])>=.65)


def single_strong(a,b):
    if not _candidate(a,b):return False
    m=_match(a,b)
    return bool(m and m['overlap']>=.72 and max(m['coverages'])>=.82 and m['dino']>=.88
            and min(m['hits'])>=12 and m['residual_m']<.022)


def run_prefix(b,frames,*,all_detectors=False,allow_single=False):
    old=defaultdict(dict);index=Counter();aliases={};sets={};events=[]
    for f in frames:
        fid=f['id'];src=(f['robot_id'],f['session_id']);hist=old[src];index[src]+=1;i=index[src]
        rows=defaultdict(list)
        for s in f['surfaces']:
            if s['entity_id'] is not None and s['quality']>=.3:rows[s['entity_id']].append(s)
        current={}
        for key,ss in rows.items():
            if key.startswith(('floor:','wall:')):continue
            o=_observation(f,key,ss,f['T_local_camera'],min_extent=.05)
            if o is not None:o['tone']=np.median(o['cols'],axis=0);current[key]=o
        # Existing proposals are disposable if the two owners ever reappear
        # together. Never use a previously promoted owner as an additional voter.
        for k in list(aliases):
            if k[:2]==src and k[2] in rows and aliases[k] in rows:del aliases[k]
        choices=defaultdict(list)
        for new,o in current.items():
            if new in hist:continue
            for k,(birth,last,past,bad) in hist.items():
                if bad or i-last<2 or k in rows or len(past)<(1 if allow_single else 2) or (src+(k,)) in aliases:continue
                if not all_detectors and k.startswith('mask:') and new.startswith('mask:'):continue
                # A compact center cannot jump to a neighboring foreground
                # object and still be a qualified source owner.
                if any(np.linalg.norm(x['center']-o['center'])>.20+.35*min(x['extent'],o['extent'])
                       for x in past):continue
                m=[x for x in past if x['frame']['feature_space_id']==f['feature_space_id'] and match(x,o)]
                if not any(b._distinct_views(a['frame'],c['frame']) for a,c in combinations(m,2)) and not (
                    allow_single and any(b._distinct_views(x['frame'],f) and single_strong(x,o) for x in m)):continue
                # No confirmed handoff when the old interior can also explain a
                # different label visibly present in this same new capture.
                if any(match(x,v) for x in m for j,v in current.items() if j!=new):continue
                choices[new].append(k)
        counts=Counter(k for ks in choices.values() for k in ks)
        for new,ks in choices.items():
            if len(ks)==1 and counts[ks[0]]==1:
                aliases[src+(new,)]=ks[0]
                events.append(dict(robot=src[0],session=src[1],old=ks[0],new=new,frame=fid))
        sets[fid]={uid('entity',*src,k):uid('entity',*src,aliases.get(src+(k,),k))
                   for k in {s['entity_id'] for s in f['surfaces']} if k is not None}
        for k in rows:
            if k.startswith(('wall:','floor:')):continue
            birth,last,past,bad=hist.get(k,(i,i,[],False))
            if k in current:past=(past+[current[k]])[-8:]
            else:bad=True
            hist[k]=(birth,i,past,bad)
    return sets,events


def missed_opportunities(fs,samples,visibility):
    """Oracle-identified failed gate census. Diagnostic only, never creates a prediction."""
    by_src=defaultdict(int);known=set();last={};counts=defaultdict(Counter)
    for f in fs:
        fid=f['id'];src=(f['robot_id'],f['session_id']);by_src[src]+=1;i=by_src[src];rows=defaultdict(list)
        for s in f['surfaces']:
            if s['entity_id'] is not None and s['quality']>=.3:rows[s['entity_id']].append(s)
        lookup={uid('entity',*src,k):k for k in rows}
        obs={k:_observation(f,k,v,f['T_local_camera'],min_extent=.05) for k,v in rows.items()
             if not k.startswith(('floor:','wall:'))}
        labels=node_names(samples.get(fid,{}))
        for name in sorted(visibility[src[0]][fid]):
            curr={lookup[owner] for owner,label in labels.items() if owner in lookup and label==name}
            if not curr:continue
            key=src,name
            if key in last:
                j,previous,old=last[key]
                if i>j+1 and not (previous&curr):
                    c=counts['architecture' if name.startswith('architecture/') else 'furnishing'];c['disjoint_after_gap']+=1
                    pairs=[(k,l,old.get(k),obs.get(l)) for k in previous for l in curr]
                    c['both_have_valid_compact_observation']+=any(x and y for _,_,x,y in pairs)
                    pairs=[(k,l,x,y) for k,l,x,y in pairs if x and y and not (k.startswith('mask:') and l.startswith('mask:'))]
                    c['at_least_one_native']+=bool(pairs)
                    pairs=[(k,l,x,y) for k,l,x,y in pairs if src+(l,) not in known and k not in rows]
                    c['new_birth_old_absent']+=bool(pairs)
                    c['compatible_center']+=any(np.linalg.norm(x['center']-y['center'])<=.20+.35*min(x['extent'],y['extent'])
                                                for k,l,x,y in pairs)
                    c['pass_one_bidirectional_witness']+=any(match(x,y) for k,l,x,y in pairs)
            last[key]=(i,curr,obs)
        known.update(src+(k,) for k in rows)
    return dict(counts)


def evaluate(run):
    b,fs,_=load_inputs(run);local,native_events=run_prefix(b,fs);any_local,any_events=run_prefix(b,fs,all_detectors=True)
    strong,strong_events=run_prefix(b,fs,all_detectors=True,allow_single=True)
    c=load_cohort(run,physical_surfaces=True,include_point_votes=True)
    samples=observation_votes(c,fs);order=[f['id'] for f in fs]
    sources={f['id']:(f['robot_id'],f['session_id']) for f in fs}
    scores={}
    for name,override in (('original',None),('native_reacquire',local),('all_detectors_reacquire',any_local),
                          ('independent_high_precision_view',strong)):
        ss,_=online_score(order,samples,c['visibility'],sources,None,raw_overrides=override)
        scores[name]={k:sum(r[k] for r in ss.values()) for k in (
            'adjacent_disjoint_ids','reacquired_disjoint_ids','reacquired_transitions',
            'ids_with_two_names_on_two_captures_each')}
    labels=defaultdict(Counter);total=Counter()
    for r in c['rows']:
        key=(r['robot'],r['session'],r['raw_eid']);vs,n=c['point_votes'][r['frame'],r['raw_sid']]
        labels[key].update(vs);total[key]+=n
    for events in (native_events,any_events,strong_events):
        for e in events:
            keys=[(e['robot'],e['session'],e[k]) for k in ('old','new')]
            e['truth']=[classify(labels[k],total[k])[0] for k in keys]
    return dict(run=run.name,scores=scores,native_events=native_events,all_detector_events=any_events,strong_events=strong_events,
                why_gaps_were_missed_truth_diagnostic=missed_opportunities(fs,samples,c['visibility']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='+')
    a=p.parse_args()
    print(json.dumps([evaluate(r) for r in a.runs],indent=2,allow_nan=False))
