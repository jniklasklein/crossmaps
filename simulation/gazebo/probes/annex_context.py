"""Annex paired context withholding replay, not an online merge or a new ranking.

All raw RGB-D checks are frozen before scoring. The guard sees only each
measured pair and its fitted transform. Queries, rank order, first-promotion
rules and independent local gauges are identical to the material control.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from annex_material import all_jobs, arm_results, counts
from annex_negative import CONFIG, provenance
from annex_score import APP, VERIFY, error, geometry, grade, load, sha, worker_settings
from collab_backend import plain
from collab_evaluation import rigid

CACHE = 'context-raw-rgbd-v1.json'


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def sources(survey):
    snap = provenance(survey/'captures',survey/'features',survey/'truth.json')
    snap['code'].update({p.name:sha(p) for p in (Path(__file__).with_name('annex_material.py'),
                                                APP/'collab_material_evidence.py')})
    snap.update(positive=sha(survey/'score.json'),negative=sha(survey/'negative.json'))
    return dict(control=snap,material=sha(survey/'material.json'),
                verifier=VERIFY,opencv=cv2.__version__,numpy=np.__version__)


def controls(survey,frozen):
    pos,neg,material = [json.loads((survey/name).read_bytes())
                        for name in ('score.json','negative.json','material.json')]
    receipt = frozen['control']
    for report in (pos,neg):
        prior = report['receipt']
        if (any(prior[k]!=receipt[k] for k in ('truth','captures','features'))
                or any(receipt['code'][p]!=s for p,s in prior['code'].items())
                or report['verifier']!=VERIFY):
            raise ValueError('Different source, input or verifier')
    if material['receipt']!=receipt or material['config']!=CONFIG or material['verifier']!=VERIFY:
        raise ValueError('Different material control')
    held = {(q,t) for q,targets in pos['checks'].items() for t in targets}
    def selected(report):
        return {p for _,_,_,jobs in all_jobs(report) for p in jobs}
    picked = selected(pos)
    disjoint = selected(neg)
    if not picked <= held or len(disjoint)!=neg['unique_checks']:
        raise ValueError('Missing prior check')
    cohorts = dict(positive_all=held,positive_top2=picked,negative_top2=disjoint,union=held|disjoint)
    return pos,neg,material,cohorts


def parse_cache(payload, identity, pairs):
    rows = payload['rows']
    if (payload['identity']!=identity or digest(rows)!=payload['sha256']
            or [(q,t) for q,t,_ in rows]!=sorted(pairs)):
        raise ValueError('Changed RGB-D cache inputs, results or pairs')
    raw = {}
    for q,t,v in rows:
        if type(v['ok']) is not bool:
            raise ValueError('Invalid native check')
        if v['ok']:
            for key in ('T_target_source','T_ransac_target_source','T_icp_target_source'):
                if key in v:
                    v[key] = rigid(v[key])
            if 'T_target_source' not in v:
                raise ValueError('Missing transform')
        raw[q,t] = v
    return raw


def grid(survey,identity,pairs,data,workers):
    cache = survey/CACHE
    if cache.is_symlink():
        raise ValueError('Expected a local cache')
    if not cache.exists():
        def fit(pair):
            q,t = pair
            return [q,t,plain(geometry.verify_rgbd(data[q],data[t],**VERIFY))]
        print('Computing',len(pairs),'blind RGB-D checks',flush=True)
        with worker_settings(len(data)),ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(fit,sorted(pairs)))
        if sources(survey)!=identity:
            raise ValueError('Inputs changed')
        payload = dict(identity=identity,rows=rows,sha256=digest(rows))
        with cache.open('x') as stream:
            json.dump(payload,stream,allow_nan=False,separators=(',',':'))
    return parse_cache(json.loads(cache.read_bytes()),identity,pairs)


def setup(survey,workers=4):
    frozen = sources(survey)
    pos,neg,material,cohorts = controls(survey,frozen)
    queries,peers,labels = load(survey/'captures',survey/'features',survey/'truth.json')
    data = {x['id']:x for x in queries+peers}
    gauges = {}
    for key,frame in data.items():
        gauge = frame['robot_id'],frame['block']
        room = labels[key]['room']
        if room!=gauges.setdefault(gauge,room):
            raise ValueError('Mixed gauge')
    raw = grid(survey,frozen,cohorts['union'],data,workers)
    print('Loaded',len(raw),'checks:',sha(survey/CACHE),flush=True)
    return frozen,pos,neg,material,cohorts,data,labels,raw


def assess_fits(data,raw,assess):
    # No poses, schedule, block, camera index, pose graph or simulator labels.
    fields = ('rgb','depth','K','surfaces','feature_space_id')  # load() converts RGB to BGR.
    views = {k:{field:f[field] for field in fields} for k,f in data.items()}
    audits = {}
    elapsed = []
    for (q,t),fit in raw.items():
        if not fit['ok']:
            continue
        pose = fit['T_target_source'].copy()
        start = time.perf_counter()
        verdict = assess(views[q],views[t],pose)
        elapsed.append(1000*(time.perf_counter()-start))
        verdict = plain(verdict)
        if any(type(verdict[k]) is not bool for k in ('veto','node_veto')):
            raise ValueError('Expected boolean veto decisions')
        audits.setdefault(q,{})[t] = verdict
    timing = dict(fits=len(elapsed),total_ms=round(sum(elapsed),3),
                  p50_p95_ms=np.round(np.percentile(elapsed,[50,95]),4).tolist() if elapsed else [],
                  mean_ms_per_check=round(sum(elapsed)/max(1,len(raw)),4))
    return audits,timing


def withheld(raw,audits,key):
    return {p:(dict(fit,ok=False,reason='context_withheld',verification_stage='context_check')
               if fit['ok'] and audits[p[0]][p[1]][key] else fit)
            for p,fit in raw.items()}


def truth_check(raw,labels,pos,neg,cohorts):
    correct = set()
    for (q,t),fit in raw.items():
        if fit['ok'] and labels[q]['room']==labels[t]['room']:
            gt = np.linalg.inv(labels[t]['T_world_camera']) @ labels[q]['T_world_camera']
            if grade(error(fit['T_target_source'],gt)):
                correct.add((q,t))
        if (q,t) in cohorts['positive_all']:
            expected = pos['checks'][q][t]
            if fit['ok']!=expected['ok'] or ((q,t) in correct)!=expected['correct']:
                raise ValueError('Different raw checks or grading')
    disjoint = cohorts['negative_top2']
    if (correct.intersection(disjoint) or
            {p for p in disjoint if raw[p]['ok']} != {(x['q'],x['t']) for x in neg['wrong_fit_errors']}):
        raise ValueError('Different disjoint fits')
    return correct


def first_delta(row):
    def first(arm):
        return min((e['at_check'] for e in row[arm]['events'] if e['correct']),default=None)
    before, after = first('raw'),first('filtered')
    row.update(first_true_before=before,first_true_after=after,
               first_true_delta=after-before if before is not None and after is not None else None,
               retained_true_fits=row['true_fits']-row['vetoed_true'],
               retained_false_fits=row['false_fits']-row['vetoed_false'])


def treatment(pos,neg,material,cohorts,data,raw,after,correct):
    result = dict(unique_totals={name:counts(pairs,raw,after,correct) for name,pairs in cohorts.items()})
    for section,report in [('positive',pos),('negative',neg)]:
        result[section] = arms = arm_results(report,data,raw,after,correct)
        for bank,rows in arms.items():
            for mode,row in rows.items():
                reference = material[section][bank][mode]['raw']
                if plain(row['raw'])!=reference:
                    raise ValueError('Different raw first-promotion replay')
                first_delta(row)
    result['vetoed'] = [p for p in raw if raw[p]['ok'] and not after[p]['ok']]
    return result


def run(survey,out=None,cache_only=False,workers=4):
    if (out is None)!=cache_only:
        raise ValueError('Specify either --cache-only or a new output file')
    if out is not None and out.exists():
        raise FileExistsError(out)
    start = time.perf_counter()
    frozen,pos,neg,material,cohorts,data,labels,raw = setup(survey,workers)
    if cache_only:
        truth_check(raw,labels,pos,neg,cohorts)
        return
    guard = APP/'collab_scene_context.py'
    def code():
        return {p.name:sha(p) for p in (Path(__file__),guard,survey/CACHE)}
    digests = code()
    from collab_scene_context import assess
    audits,timing = assess_fits(data,raw,assess)
    correct = truth_check(raw,labels,pos,neg,cohorts)
    treatments = {}
    for name,key in [('graph','veto'),('nodes','node_veto')]:
        after = withheld(raw,audits,key)
        result = treatment(pos,neg,material,cohorts,data,raw,after,correct)
        treatments[name] = result
        print(name,result['unique_totals']['union'],flush=True)
    if sources(survey)!=frozen or code()!=digests:
        raise ValueError('Sources changed')
    report = dict(scope=__doc__,receipt=frozen,code=digests,config=CONFIG,
                  diagnostics=audits,treatments=treatments,timing=timing,
                  elapsed_s=round(time.perf_counter()-start,3),
                  interpretation='First true event is the 1-based check position in the frozen schedule; '
                                 'delta is filtered minus baseline, null if either missing. '
                                 'Timing is the one combined guard call per distinct passing fit, '
                                 'not transmitted bytes or live runtime.')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey',type=Path)
    parser.add_argument('out',type=Path,nargs='?')
    parser.add_argument('--cache-only',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))
