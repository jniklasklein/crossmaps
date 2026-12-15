"""Pair-only E12. Grade after selection; no link or shared frame inherited."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from challenge_replay import freeze, thaw, revise, encode, sparse, ev, e9
from collab_retrieval_exchange import _encode_evidence
from duo_inputs import cases
from duo_policy import Decisions, plan


def compare(views, grid, order):
    if len({v['robot_id'] for v in views})!=2:
        raise ValueError('Two peer archives required')
    visits = sparse.clusters(views)
    sizes = {t:len(_encode_evidence(views[t])) for t in {t for _,t in order}}
    plans = plan(views,order,visits,sizes)
    bank = freeze(views,grid,order)
    _,records,edges,veto,poses = thaw(views,bank)
    trace,audit = revise(views,records,poses,veto)
    clear = {tuple(row['pair']) for row in audit['audits'] if not row['retained']}
    flags = {p:f['depth'] or (f['scene'] and p not in clear) for p,f in veto.items()}
    policy = Decisions(views,poses)
    results = {}
    for key,schedule in plans.items():
        targets = sorted({t for q,t in schedule})
        row = policy.decide(schedule,trace,edges,visits,flags)
        results[key] = dict(row,targets=targets,bytes=sum(sizes[i] for i in targets))
    return dict(order=[f['id'] for f in views],visits=len(set(visits)),
                binding=bank['binding'],audit=audit,results=results)


def score(result,grid,ref,grader,errors=False):
    ids = result['order']
    for row in result['results'].values():
        for pick in row['selected'].values():
            if pick is not None:
                grades = {grader(ref,ids[a],ids[b],grid[a,b]) for a,b in pick['pairs']}
                pick['outcome'] = ('wrong' if 'wrong' in grades else
                                   'unscored' if 'unscored' in grades else 'correct')
                if errors and 'unscored' not in grades:
                    pick['fit_errors'] = [
                        ev.error(grid[a,b]['T_target_source'],
                                 np.linalg.inv(ev.rigid(ref[ids[b]])) @ ev.rigid(ref[ids[a]]))
                        for a,b in pick['pairs']]


def run(group,folder,out,cache=None,workers=3):
    if out.exists():
        raise FileExistsError(out)
    code = e9.policy()
    reports = {}
    for name,views,grid,order,labels,grade in cases(group,folder,cache,workers):
        with ev.worker_settings(len(views)):
            report = compare(views,grid,order)
        score(report,grid,labels(),grade,errors=group=='aria')
        reports[name] = report
        if group in ('aria','twins'):
            print(name,[k for k,r in report['results'].items() if r['selected']['duo']],flush=True)
    if not reports or e9.policy()!=code:
        raise ValueError('Missing inputs or policy changed')
    with out.open('x') as stream:
        stream.write(encode(dict(code=code,group=group,cases=reports))+'\n')
    print(group,Counter(pick['outcome'] for r in reports.values()
                        if (pick:=r['results']['full']['selected']['duo'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['aria','terminal','annex','twins'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    run(**vars(parser.parse_args()))
