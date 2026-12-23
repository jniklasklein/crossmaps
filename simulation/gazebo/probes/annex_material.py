"""Frozen post-fit veto on prior Annex jobs. No reranking or extra search.

Recompute native RGB-D fits blind on the exact score.json and negative.json
pair union. Keep trial order fixed. Veto only after a fit passes. For each
A/B block independently, test native first promotion in query/rank order,
with and without that veto. A disjoint block's activation is a potential
risk even when the true block also activates. Not a joint pose graph.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from annex_negative import CONFIG, provenance
from annex_score import APP, VERIFY, error, geometry, grade, load, sha, worker_settings
from benchmark_alignment_peer import first_promotions
from collab_material_evidence import contradiction


def vetoed(fit, source, target):
    if not fit['ok']:
        return False
    # Native _check_candidate passes TARGET first. The predicate projects
    # its second argument into the first with the supplied transformation.
    T = fit['T_target_source']
    result = contradiction(target,source,T)
    if result != contradiction(source,target,np.linalg.inv(T)):
        raise ValueError('Material verdict inconsistent under pose reversal')
    return result


def filtered(grid, data):
    return {p:(dict(fit,ok=False,reason='cross_view_material_conflict',
                    verification_stage='material_check') if vetoed(fit,data[p[0]],data[p[1]]) else fit)
            for p,fit in grid.items()}


def counts(pairs, grid, after, correct):
    good = {p for p in pairs if p in correct}
    bad = {p for p in pairs if grid[p]['ok'] and p not in correct}
    return dict(checks=len(pairs),true_fits=len(good),false_fits=len(bad),
                vetoed_true=sum(not after[p]['ok'] for p in good),
                vetoed_false=sum(not after[p]['ok'] for p in bad),
                true_queries=len({q for q,t in good}),
                retained_true_queries=len({q for q,t in good if after[q,t]['ok']}))


def promotions(jobs,data,grid,correct):
    # CONFIG deliberately keeps the backend veto OFF. Its inputs are either
    # the untouched fit or the same fit already vetoed once above.
    groups = defaultdict(list)
    for i,(q,t) in enumerate(jobs,1):
        block = data[q]['block'],data[t]['block']
        groups[block].append(dict(source=q,target=t,time_s=i))
    events = []
    for checks in groups.values():
        frames = {c[k]:data[c[k]] for c in checks for k in ('source','target')}
        result = first_promotions(dict(checks=checks),list(frames.values()),CONFIG,grid)
        if 'rover_a' in result:
            index, active = result['rover_a']
            if len(active)<2 or any(not grid[p]['ok'] for p in active):
                raise ValueError('Non-verified activation')
            events.append(dict(at_check=index, correct=all(p in correct for p in active), active=active))
    false = sum(not e['correct'] for e in events)
    return dict(blocks_checked=len(groups),false_promotions=false,
                true_promotions=len(events)-false,events=events)


def all_jobs(report):
    for row in report['results']:
        for name,arm in row['arms'].items():
            jobs = [(q,t) for q,targets in arm['top2'].items() for t in targets]
            if len(jobs)!=len(set(jobs)) or len(jobs)!=arm['checks']:
                raise ValueError('Inconsistent top-two schedule')
            yield row['name'],name,arm,jobs


def arm_results(report,data,raw,after,correct):
    rows = defaultdict(dict)
    for trial,name,arm,jobs in all_jobs(report):
        result = counts(jobs,raw,after,correct)
        if (result['true_fits']!=arm.get('correct_checks',0)
            or result['false_fits']!=arm.get('false_checks',arm.get('false_fits'))
            or result['true_queries']!=arm.get('hits',{}).get('2',0)):
            raise ValueError('Did not reproduce prior native checks')
        result['raw'] = promotions(jobs,data,raw,correct)
        result['filtered'] = promotions(jobs,data,after,correct)
        if result['raw']['false_promotions']!=arm.get('promoted_blocks',result['raw']['false_promotions']):
            raise ValueError('Did not reproduce negative-control activations')
        rows[trial][name] = result
    return dict(rows)


def run(survey,out,workers=4):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    args = survey/'captures',survey/'features',survey/'truth.json'
    pos_path, neg_path = survey/'score.json',survey/'negative.json'
    def freeze():
        snap = provenance(*args)
        snap['code'].update({p.name:sha(p) for p in (Path(__file__),APP/'collab_material_evidence.py')})
        snap.update(positive=sha(pos_path), negative=sha(neg_path))
        return snap
    frozen = freeze()
    pos, neg = (json.loads(p.read_bytes()) for p in (pos_path,neg_path))
    for report in (pos,neg):
        prior = report['receipt']
        if (any(prior[k]!=frozen[k] for k in ('truth','captures','features'))
                or any(frozen['code'][p]!=s for p,s in prior['code'].items())
                or report['verifier']!=VERIFY):
            raise ValueError('Different source, input or verifier')
    queries,peers,labels = load(*args)
    data = {x['id']:x for x in queries+peers}
    gauges = defaultdict(set)
    for key,frame in data.items():
        gauges[frame['robot_id'],frame['block']].add(labels[key]['room'])
    if any(len(rooms)!=1 for rooms in gauges.values()):
        raise ValueError('Mixed gauge')
    held = {(q,t) for q,targets in pos['checks'].items() for t in targets}
    def selected(report):
        return {p for _,_,_,jobs in all_jobs(report) for p in jobs}
    picked = selected(pos)
    disjoint = selected(neg)
    if not picked <= held or len(disjoint)!=neg['unique_checks']:
        raise ValueError('Missing prior check')
    def fit(pair):
        q,t = pair
        return pair,geometry.verify_rgbd(data[q],data[t],**VERIFY)
    all_pairs = held | disjoint
    with worker_settings(len(data)),ThreadPoolExecutor(max_workers=workers) as pool:
        raw = dict(pool.map(fit, sorted(all_pairs)))
    after = filtered(raw,data)
    correct = set()
    for (q,t),v in raw.items():
        if v['ok'] and labels[q]['room']==labels[t]['room']:
            gt = np.linalg.inv(labels[t]['T_world_camera']) @ labels[q]['T_world_camera']
            if grade(error(v['T_target_source'],gt)):
                correct.add((q,t))
        if (q,t) in held:
            expected = pos['checks'][q][t]
            if v['ok']!=expected['ok'] or ((q,t) in correct)!=expected['correct']:
                raise ValueError('Prior verifier or grading mismatch')
    if ({p for p in disjoint if raw[p]['ok']} != {(x['q'],x['t']) for x in neg['wrong_fit_errors']}
            or correct.intersection(disjoint)):
        raise ValueError('Different negative-control checks')
    totals = {name:counts(pairs,raw,after,correct) for name,pairs in
              [('positive_all',held),('positive_top2',picked),('negative_top2',disjoint),('union',all_pairs)]}
    print(json.dumps(totals),flush=True)
    results = dict(scope=__doc__,receipt=frozen,config=CONFIG,verifier=VERIFY,unique_totals=totals,
                   vetoed=[p for p in sorted(raw) if raw[p]['ok'] and not after[p]['ok']],
                   positive=arm_results(pos,data,raw,after,correct),
                   negative=arm_results(neg,data,raw,after,correct))
    if freeze()!=frozen:
        raise ValueError('Files changed during replay')
    with out.open('x') as stream:
        json.dump(results,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))
