"""Transfer the frozen Annex context checks to an independent moved-prop survey.

The room labels select libraries, not rankings. Run native RGB-D on the full
query × library grid, test each passing fit blind, and only then grade. Replay
the four unchanged rankers' top two in capture then rank order. Each pair of
local coordinate blocks has a separate empty backend; its first promotion
is a potential risk or success, not a simultaneous live graph update.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

from annex_context import assess_fits, digest, first_delta, parse_cache, withheld
from annex_material import all_jobs, arm_results, counts
from annex_negative import CONFIG, provenance
from annex_score import (APP, LIMIT, SCORING, VERIFY, _encode_evidence, cohorts, error,
                         geometry, grade, load, rank, score, sha, worker_settings)
from collab_backend import plain
from collab_scene_context import assess

CACHE = 'transfer-raw-rgbd-v1.json'


def sources(survey):
    snap = provenance(survey/'captures',survey/'features',survey/'truth.json')
    probe = Path(__file__)
    files = (probe, probe.with_name('annex_context.py'),probe.with_name('annex_material.py'),
             APP/'collab_material_evidence.py',APP/'collab_scene_context.py')
    snap['code'].update({p.name:sha(p) for p in files})
    return dict(control=snap,verifier=VERIFY,opencv=cv2.__version__,numpy=np.__version__)


def schedules(queries,peers,labels):
    counts_by_room = Counter((labels[f['id']]['kind'],labels[f['id']]['room']) for f in peers)
    if len(queries)!=8 or sorted((k,n) for (k,_),n in counts_by_room.items()) != (
            [('reference',6)] + [('similar',4)]*4 + [('varied',4)]*2):
        raise ValueError('Expected 8 queries, 6 reference views and 4 views per distractor')
    gauges = {}
    for f in queries+peers:
        key = f['robot_id'],f['block']
        room = labels[f['id']]['room']
        if gauges.setdefault(key,room)!=room:
            raise ValueError('Mixed local gauge')

    def summary(f):
        return {k:f[k] for k in ('id','robot_id','source_id','feature_space_id',
                                 'global_descriptor','surfaces')}
    left = [summary(f) for f in queries]
    reports = {s:dict(results=[]) for s in ('positive','negative')}
    for name,bank in cohorts(peers,labels):
        if name not in ('reference','similar_4','varied_2','combined'):
            continue
        for section in reports:
            rows = [summary(f) for f in bank
                    if section=='positive' or labels[f['id']]['kind']!='reference']
            if rows:
                reports[section]['results'].append(dict(name=name,peer_views=len(rows),
                                                       arms=rank(left,rows)))
    return reports


def grid(survey,frozen,pairs,data,workers):
    cache = survey/CACHE
    if cache.is_symlink():
        raise ValueError('Expected local raw cache')
    if not cache.exists():
        # Restrict native verification to the requested image evidence.
        fields = ('id','robot_id','source_id','session_id','stamp_ns','rgb','depth','K')
        views = {k:{field:f[field] for field in fields} for k,f in data.items()}
        def verify(pair):
            q,t = pair
            return [q,t,plain(geometry.verify_rgbd(views[q],views[t],**VERIFY))]
        print('Computing',len(pairs),'blind RGB-D checks',flush=True)
        with worker_settings(len(data)),ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(verify,sorted(pairs)))
        if frozen!=sources(survey):
            raise ValueError('Inputs changed')
        payload = dict(identity=frozen,rows=rows,sha256=digest(rows))
        with cache.open('x') as stream:
            json.dump(payload,stream,allow_nan=False,separators=(',',':'))
    return parse_cache(json.loads(cache.read_bytes()),frozen,pairs)


def grade_grid(raw,labels):
    checks = defaultdict(dict)
    correct = set()
    for (q,t),fit in raw.items():
        other = labels[q]['room']!=labels[t]['room']
        row = dict(ok=fit['ok'],correct=False,wrong_room=other,reason=fit.get('reason'))
        if fit['ok']:
            expected = np.linalg.inv(labels[t]['T_world_camera']) @ labels[q]['T_world_camera']
            delta = error(fit['T_target_source'],expected)
            row.update(correct=not other and grade(delta),error_m_deg=list(delta))
            if row['correct']:
                correct.add((q,t))
        checks[q][t] = row
    return dict(checks),correct


def grade_schedules(reports,checks,correct,peers):
    positive = defaultdict(list)
    for q,t in sorted(correct):
        positive[q].append(t)
    sizes = {f['id']:len(_encode_evidence(f)) for f in peers}
    pairs = {}
    for section,report in reports.items():
        for trial in report['results']:
            for arm in trial['arms'].values():
                score(arm,positive,checks,sizes)
        pairs[section+'_top2'] = {p for _,_,_,jobs in all_jobs(report) for p in jobs}
    if not all(checks[q][t]['wrong_room'] for q,t in pairs['negative_top2']):
        raise ValueError('Reference in a disjoint library')
    pairs['reference_all'] = {(q,t) for q,targets in checks.items() for t,row in targets.items()
                              if not row['wrong_room']}
    pairs['positive_all'] = pairs['reference_all'] | pairs['positive_top2']
    pairs['union'] = pairs['positive_all'] | pairs['negative_top2']
    return dict(positive),sizes,pairs


def treatment(reports,pairs,data,raw,after,correct):
    result = dict(unique_totals={k:counts(v,raw,after,correct) for k,v in pairs.items()},
                  vetoed=[p for p in raw if raw[p]['ok'] and not after[p]['ok']])
    for section,report in reports.items():
        result[section] = arms = arm_results(report,data,raw,after,correct)
        for bank,mode,_,jobs in all_jobs(report):
            row = arms[bank][mode]
            first_delta(row)
            lost = {q for q,t in jobs if (q,t) in correct}
            lost -= {q for q,t in jobs if (q,t) in correct and after[q,t]['ok']}
            row['lost_true_queries'] = sorted(lost)
            wrong = [p for p in jobs if p not in correct and raw[p]['ok']]
            row['false_queries'] = len({q for q,t in wrong})
            row['retained_false_queries'] = len({q for q,t in wrong if after[q,t]['ok']})
    return result


def run(survey,out,workers=4):
    if out.exists() or out.resolve()==(survey/CACHE).resolve():
        raise FileExistsError(out)
    start = time.perf_counter()
    frozen = sources(survey)
    queries,peers,labels = load(survey/'captures',survey/'features',survey/'truth.json')
    reports = schedules(queries,peers,labels)
    data = {x['id']:x for x in queries+peers}
    jobs = {(q['id'],t['id']) for q in queries for t in peers}
    cached = (survey/CACHE).exists()
    begin = time.perf_counter()
    raw = grid(survey,frozen,jobs,data,workers)
    cache_sha = sha(survey/CACHE)
    ready = time.perf_counter()
    audits,timing = assess_fits(data,raw,assess)
    timing.update(cached=cached,grid_wall_s=round(ready-begin,3))
    checks,correct = grade_grid(raw,labels)
    positive,sizes,pairs = grade_schedules(reports,checks,correct,peers)
    pairs['all'] = jobs
    for kind in ('similar','varied'):
        pairs[kind+'_all'] = {(q,t) for q,t in jobs if labels[t]['kind']==kind}
    treatments = {}
    for name,key in [('graph','veto'),('nodes','node_veto')]:
        after = withheld(raw,audits,key)
        result = treatment(reports,pairs,data,raw,after,correct)
        treatments[name] = result
        print(name,result['unique_totals']['all'],flush=True)
    if sources(survey)!=frozen or sha(survey/CACHE)!=cache_sha:
        raise ValueError('Sources changed')
    report = dict(scope=__doc__,receipt=frozen,cache_sha256=cache_sha,config=CONFIG,
                  scoring={k:SCORING[k] for k in ('max_translation_m','max_rotation_deg')},
                  limit=LIMIT,queries=len(queries),peers=len(peers),eligible=len(positive),
                  feature_space=queries[0]['feature_space_id'],positive=positive,checks=checks,
                  evidence_bytes=sizes,schedules=reports,diagnostics=audits,
                  treatments=treatments,timing=timing,elapsed_s=round(time.perf_counter()-start,3),
                  interpretation='all: exhaustive 8 × 30. union: same convention as Annex 1, all '
                                 'reference plus any top-two jobs. Query hits require a correct fit. '
                                 'First true is a 1-based check position, null if absent. '
                                 'Timing is a shared guard call per distinct passing fit; '
                                 'the complete grid is an offline audit, not a search budget.')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('survey',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))
