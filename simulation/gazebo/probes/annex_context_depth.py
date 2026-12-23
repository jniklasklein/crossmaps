"""Post hoc Annex depth versus conflict-graph replay, no gate tuning.

Exactly the MajorityHistory receiver timeline (per independent B archive,
then A up through each query). Union withholds on either veto, never on
abstention. Promotions are correlated first events within each schedule
and coordinate-block pair, not independent samples or a live pose graph.
"""
import argparse
import json
from pathlib import Path

import cv2

import annex_context_history as history
from annex_context import withheld
from annex_material import all_jobs, counts, promotions
from annex_score import APP, sha
from collab_backend import plain
from maze_context_depth import Depth


class DepthTimeline:
    """Adapt only input fields and key lookup to the frozen depth control."""
    def __init__(self,views):
        self.idx = {v['id']:i for i,v in enumerate(views)}
        self.depth = Depth([{k:v[k] for k in ('K','depth','T_local_camera','source_id')}
                            for v in views])

    def assess(self,q,t,pose):
        i,j = self.idx[q],self.idx[t]
        if j>=i:
            raise ValueError('Expected archive before query')
        # Depth.check limits both banks to the current query index.
        return dict(self.depth.check(i,j,pose),abstain=False,pair_veto=False)


def compare(reports,data,raw,depth,majority,correct):
    for q,targets in depth.items():
        for t,d in targets.items():
            d['majority_veto'] = majority['diagnostics'][q][t]['veto']
            d['union_veto'] = d['veto'] or d['majority_veto']
            d['correct'] = (q,t) in correct
    grids = dict(raw=raw,depth=withheld(raw,depth,'veto'),
                 graph=withheld(raw,depth,'majority_veto'),union=withheld(raw,depth,'union_veto'))
    fits = {k:counts(raw,raw,g,correct) for k,g in grids.items()}
    if fits['graph']!=majority['history']:
        raise ValueError('Different history results')
    for row in fits.values():
        for kind in ('true','false'):
            row['retained_'+kind] = row[kind+'_fits']-row['vetoed_'+kind]
    schedules,summary = {},{}
    for section,report in reports.items():
        schedules[section] = {}
        totals = {k:dict(true_promotions=0,false_promotions=0,changed_vs_graph=0) for k in grids}
        for bank,mode,_,jobs in all_jobs(report):
            events = {k:promotions(jobs,data,g,correct) for k,g in grids.items()}
            prior = majority[section][bank][mode]
            if plain(events['raw'])!=prior['raw'] or plain(events['graph'])!=prior['history']:
                raise ValueError('Different first promotions')
            for k,row in events.items():
                for metric in ('true_promotions','false_promotions'):
                    totals[k][metric] += row[metric]
                totals[k]['changed_vs_graph'] += row!=events['graph']
            schedules[section].setdefault(bank,{})[mode] = events
        summary[section] = totals
    return dict(fits=fits,promotions=summary,schedules=schedules)


def run(prior):
    folder = prior.parent
    ledger = folder/'context-history.json'
    out = folder/'context-depth.json'
    if out.exists():
        raise FileExistsError(out)
    module = {'context1.json':history.original,'context_transfer.json':history.transfer}[prior.name]
    paths = (Path(__file__),Path(__file__).with_name('maze_context_depth.py'),
             APP/'collab_context_clearance.py',ledger)
    def snapshot():
        return dict(history.hashes(prior,module),**{p.name:sha(p) for p in paths})
    frozen = snapshot()
    pair,reports,raw,queries,peers,labels = history.inputs(prior,module,frozen)
    depth,timing = history.decisions(queries,peers,raw,DepthTimeline)
    majority = json.loads(ledger.read_bytes())
    if majority['hashes']!=history.hashes(prior,module) or majority['receipt']!=pair['receipt']:
        raise ValueError('Different majority ledger')
    _,correct = history.transfer.grade_grid(raw,labels)
    data = {x['id']:x for x in queries+peers}
    result = compare(reports,data,raw,depth,majority,correct)
    if snapshot()!=frozen or module.sources(folder)!=pair['receipt']:
        raise ValueError('Sources changed')
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=frozen,receipt=pair['receipt'],config=history.CONFIG,
                       diagnostics=depth,timing=timing,**result),stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(out,sha(out))
    print(result['fits'],result['promotions'],timing)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))
