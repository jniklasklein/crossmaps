"""Evaluate sensor-only reverse alignment and two-view evidence.

Different archives cannot vote for each other. In particular, a texture
proposal never confirms itself via a second pose using the same captures.
The reuse and partial-freshness controls deliberately relax that rule.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import Trial
from full_data import file_hash, write
from full_fusion import CONFIG
from full_rescue import Bank
from full_rescue_score import verdict
from full_score import stats
from graph_cycle20 import links, scheduled_hits, score, _controls, _pool
from graph_request19 import rerank
from graph_rules19 import seed_arms
from graph_score19 import camera
from graph_score20 import reference
from paired_images import frame


def errors(rows):
    v = [k for k in rows if k['m'] is not None]
    out = {'estimates':len(v), 'over_5m':sum(r['m']>5. for r in v)}
    for field in ('m','deg'):
        x = np.array([k[field] for k in v],float)
        if len(x):
            out[field] = dict(median=float(np.median(x)), p95=float(np.percentile(x,95)),
                              rmse=float(np.sqrt(np.mean(x*x))), maximum=float(x.max()))
    return out


def read_predictions(path, bank, radius, corners):
    with np.load(path,allow_pickle=False) as data:
        if (json.loads(data['hashes'].item())!=bank.hashes or data['radius'].item()!=radius
                or data['corners'].item()!=file_hash(corners)):
            raise ValueError('Changed corner cache')
        captures = defaultdict(lambda:(set(),set()))
        for i,l,r in data['captures']:
            captures[i][0].add(int(l))
            captures[i][1].add(int(r))
        idx = data['indices']
        models = data['poses']
        rows = data['stats']
        if (not np.all(np.diff(idx)>0) or set(idx)!=set(captures)
                or idx.min()<0 or idx.max()>=len(bank.keys) or not np.isfinite(models).all()
                or not np.isfinite(rows).all() or models.shape!=(len(idx),4,4)
                or rows.shape!=(len(idx),4) or np.any(rows[:,0]<4)
                or min(len(s) for pair in captures.values() for s in pair)<2):
            raise ValueError('Invalid texture output')
        return {i:(T,captures[i],n,rival,span) for i,T,(n,rival,_,span) in zip(idx,models,rows)}


def variants(rows):
    # Exploratory after inspecting the coverage of the raw texture winner.
    # Span refers to dimension-compatible, mutually nearest upright landmarks.
    return dict(raw=rows,
                edge={i:r for i,r in rows.items() if r[4]>=4},
                long={i:r for i,r in rows.items() if r[4]>=8},
                strong={i:r for i,r in rows.items() if r[2]>=8},
                adaptive={i:r for i,r in rows.items() if r[2]>=8 or r[4]>=4})


def registration(ev, bank, arms):
    result = {}
    for name,est in arms.items():
        rows = [ev.judge(*q,est.get(ev.rows[tuple(q)])) for q in ev.ids]
        record = stats(rows)
        del record['rows']
        record['errors'] = errors(rows)
        archive = [ev.judge(a,b,T) for i,T in est.items() for a,b in (bank.keys[i],)
                   if a in ev.known and b in ev.known]
        record['archive'] = dict(errors(archive),correct=sum(r['ok'] for r in archive),
                                 unknown=len(est)-len(archive))
        result[name] = record
    return result


def paired_errors(ev, control, candidate):
    """Same supplied centres; do not make a selective baseline look precise."""
    ids = [tuple(q) for q in ev.ids if ev.rows[tuple(q)] in control and ev.rows[tuple(q)] in candidate]
    left, right = [[ev.judge(*q, arm[ev.rows[q]]) for q in ids] for arm in (control,candidate)]
    return dict(control=errors(left), candidate=errors(right),
                improved_m=sum(a['m']>b['m'] for a,b in zip(left,right)),
                lost_correct=sum(a['ok'] and not b['ok'] for a,b in zip(left,right)),
                lost_coverage=len([q for q in ev.ids if ev.rows[tuple(q)] in control])-len(ids))


def search(job,bank,folder,e18,arms):
    trial = Trial(CONFIG,'global',{})
    views = {}
    for key,c in bank.centres.items():
        f = dict(frame(job/'data',c),surfaces=[],T_local_camera=c['camera'])
        trial._cache_features(f)
        views[key] = dict(T_local_camera=c['camera'],_view_thumbnail=f['_view_thumbnail'])
    baseline = defaultdict(dict)
    for i,T in e18.items():
        a,b = bank.keys[i]
        for q,t in ((a,b),(b,a)):
            lane = bank.centres[q]['name'],bank.centres[t]['name']
            baseline[lane][q,t] = camera(bank,i,T,q)
    reference_pool = _pool(bank,job,folder)
    archive = defaultdict(lambda:defaultdict(dict))
    for name,est in arms.items():
        for i,(T,captures,n,rival,span) in est.items():
            a,b = bank.keys[i]
            for q,t in ((a,b),(b,a)):
                lane = bank.centres[q]['name'],bank.centres[t]['name']
                archive[lane][name][q,t] = camera(bank,i,T,q),captures,n,np.linalg.norm(T[:2,3])
    result = {k:defaultdict(dict) for k in ('global','dual')}
    for row in bank.blind['links']:
        lane = row['query'],row['peer']
        visual = {tuple(v['keys']): np.array(v['camera']) for v in row['verified']}
        for ranking,out in result.items():
            order = list(map(tuple,row['order'][ranking]))
            for name,requests,fits,hits in _controls(
                    order,baseline[lane],visual,reference_pool[lane],views,trial):
                out[name][lane] = len(requests),len(set(requests)-set(order)),fits,hits
        for name in arms:
            pool = archive[lane][name]
            poses = {k:v[0] for k,v in pool.items()}
            tracks = {k:v[1] for k,v in pool.items()}
            ranks = {k:v[2] for k,v in pool.items()}
            edges = links(poses,tracks,views,trial)
            for ranking,out in result.items():
                order = list(map(tuple,row['order'][ranking]))
                for schedule,req in [('fixed',order),('second',rerank(order,ranks))]:
                    fits = {k:poses[k] for k in req if k in poses}
                    for test in ('reuse','fresh','disjoint','near'):
                        policy = 'disjoint' if test=='near' else test
                        hits = list(scheduled_hits(list(fits),edges['local',policy]))
                        if test=='near':
                            hits = [(a,b) for a,b in hits if max(pool[a][3],pool[b][3])<=10.]
                        out[name+'_'+schedule+'_'+test][lane] = (
                            len(req),len(set(req)-set(order)), fits, hits)
    return result


def combine(lanes, control, order, local):
    """Select the earlier *complete proof*. No pooling individual fits.

    A pair may have two different poses. Keep the corresponding pose
    per proof, including when both channels saw the very same request.
    """
    lookup = {pair:i for i,pair in enumerate(order)}
    events, fits = [], {}
    for branch,name in enumerate((control,local)):
        requests, swaps, poses, hits = lanes[name]
        if swaps or requests!=len(order):
            raise ValueError('Expected fixed requests')
        for left,right in hits:
            events.append((lookup[right],branch,lookup[left],left,right))
            for k in (left,right):
                fits[branch,k] = poses[k]
    return [(fits[a,l],fits[a,r],l,r,a) for _,a,_,l,r in sorted(events)]


def supplement(decisions, bank, ev):
    out = {}
    for ranking, arms in decisions.items():
        out[ranking] = {}
        for variant in ('raw','strong','adaptive','edge'):
            local = 'near_'+variant+'_fixed_near'
            totals, right, base = Counter(), set(), set()
            for item in bank.blind['links']:
                lane = item['query'],item['peer']
                order = list(map(tuple,item['order'][ranking]))
                events = combine({k:arms[k][lane] for k in ('e19',local)},'e19',order,local)
                seen = False
                for j,(A,B,l,r,channel) in enumerate(events):
                    status = verdict([ev.judge(t,q,T,camera=True)['ok']
                                      if q in ev.known and t in ev.known else None
                                      for (q,t),T in ((l,A),(r,B))])
                    totals['all_'+status] += 1
                    if channel==0 and not seen:
                        seen = True
                        if status=='correct':
                            base.add(frozenset(lane))
                    if j==0:
                        totals['first_'+status] += 1
                        totals['first_local' if channel else 'first_baseline'] += 1
                        if status=='correct':
                            right.add(frozenset(lane))
                if not events:
                    totals['first_none'] += 1
                totals['requests'] += len(order)
            for x in ('first','all'):
                for y in ('correct','wrong','unknown'):
                    totals.setdefault(x+'_'+y,0)
            out[ranking][variant] = dict(totals,distinct_correct=len(right),
                new=sorted(sorted(a) for a in right-base),lost=sorted(sorted(a) for a in base-right))
    return out


def evaluate(job,flags,folder,structure,neighbours,depth,labels,baseline,previous,work):
    cv2.setNumThreads(1)
    bank = Bank(job)
    e18 = seed_arms(bank,flags,structure,neighbours)['e18']
    paths = [work/f for f in ('corners.npz','near.npz','street.npz')]
    arms = {prefix+'_'+k:v for path,prefix,radius in zip(paths[1:],('near','street'),(15,30))
            for k,v in variants(read_predictions(path,bank,radius,paths[0])).items()}
    decisions = search(job,bank,folder,e18,arms)
    est = {k:{i:r[0] for i,r in v.items()} for k,v in arms.items()}
    est['e18'] = e18
    pool = _pool(bank,job,folder)
    from graph_rules19 import models, transform
    graph,_ = models(folder,bank,'flat')
    margin = dict(e18)
    graph_only = {}
    for i,model in graph.items():
        a,b = bank.keys[i]
        lane = bank.centres[a]['name'],bank.centres[b]['name']
        if pool[lane].get((a,b),{}).get('margin'):
            margin.setdefault(i,transform(model))
            graph_only[i] = transform(model)
    est['margin'] = margin
    est['graph_only'] = graph_only
    for mode in ('strong','adaptive','raw'):
        paired = {**est['street_'+mode],**est['near_'+mode]}
        est['nested_'+mode] = paired
        est['nested_graph_'+mode] = {**graph_only,**paired}
    ev,ref = reference(bank,job,flags,folder,structure,neighbours,depth,labels,baseline,previous)
    given,blind = registration(ev,bank,est),score(decisions,ev)
    for key in ('e18','margin'):
        for field in ('correct','wrong','missed','strict','bins'):
            if given[key][field]!=ref['given'][key][field]:
                raise ValueError('Different control: '+key)
    paired = {k:paired_errors(ev,margin,est[k]) for k in ('street_adaptive','nested_graph_adaptive')}
    return dict(inputs={p.name:file_hash(p) for p in paths+[previous]},given=given,blind=blind,paired=paired,
                combined=supplement(decisions,bank,ev))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','flags','folder','structure','neighbours','depth','labels',
                'baseline','previous','work'):
        p.add_argument(key,type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',type=Path)
    g.add_argument('--out',type=Path)
    args = vars(p.parse_args())
    out,check = args.pop('out'),args.pop('check')
    result = evaluate(**args)
    if check:
        if result!=json.loads(check.read_bytes()):
            raise ValueError('Different results')
        print('Reproduced reverse E20.')
    else:
        write(out,result)
        print('Scored reverse E20.')
