"""Causal MajorityHistory sensitivity check on two prior Annex pair replays.

B is an existing archive. Each B coordinate block has its own independent
history, B views first then the A stream. Only views through the current A
query are eligible. Withhold on veto only, never on abstention. The checker
was developed on maze footage; both Annex pair results were already known.
Schedule-level promotion counts overlap and are not independent trials.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import annex_context as original
import annex_context_transfer as transfer
from annex_material import arm_results, counts
from annex_negative import CONFIG
from annex_score import APP, load, sha
from collab_backend import plain
from collab_context_history import MajorityHistory


def hashes(prior,module):
    script = Path(__file__)
    files = (script,script.with_name('annex_context_transfer.py'),
             APP/'collab_context_history.py',prior,prior.parent/module.CACHE)
    return {p.name:sha(p) for p in files}


def inputs(prior,module,snapshot):
    folder = prior.parent
    pair = json.loads(prior.read_bytes())
    if pair['receipt']!=module.sources(folder) or pair['config']!=CONFIG:
        raise ValueError('Different inputs or control code')
    if module is original:
        for name,expected in pair['code'].items():
            path = (APP if name.startswith('collab') else Path(__file__).parent)/name
            actual = snapshot[name] if name==module.CACHE else sha(path)
            if actual!=expected:
                raise ValueError('Different original replay or cached grid')
        pos,neg,_,sets = original.controls(folder,pair['receipt'])
        reports = dict(positive=pos,negative=neg)
        jobs = sets['union']
    else:
        if snapshot[module.CACHE]!=pair['cache_sha256']:
            raise ValueError('Different transfer grid')
        reports = pair['schedules']
        jobs = {(q,t) for q,targets in pair['checks'].items() for t in targets}
    payload = json.loads((folder/module.CACHE).read_bytes())
    raw = original.parse_cache(payload,pair['receipt'],jobs)
    queries,peers,labels = load(folder/'captures',folder/'features',folder/'truth.json')
    return pair,reports,raw,queries,peers,labels


def decisions(queries,peers,raw,history_type=MajorityHistory):
    fields = ('rgb','depth','K','surfaces','feature_space_id',
              'id','robot_id','source_id','T_local_camera')
    def view(frame):
        return {k:frame[k] for k in fields}
    if len({q['block'] for q in queries})!=1:
        raise ValueError('Expected one A coordinate block')
    by_block = defaultdict(list)
    for t in peers:
        by_block[t['block']].append(view(t))
    left = [view(q) for q in queries]
    audits,times = {},[]
    for bank in by_block.values():
        # History.assess caps neighborhood lookup at the later endpoint.
        # Also process in receipt order so no internal cache sees future A.
        archive = history_type(bank+left)
        for a in left:
            for b in bank:
                q,t = a['id'],b['id']
                fit = raw.get((q,t))
                if fit is None or not fit['ok']:
                    continue
                pose = fit['T_target_source'].copy()
                start = perf_counter()
                verdict = plain(archive.assess(q,t,pose))
                times.append(1000*(perf_counter()-start))
                if (not np.array_equal(pose,fit['T_target_source'])
                        or any(type(verdict[k]) is not bool for k in ('veto','abstain','pair_veto'))
                        or (verdict['pair_veto'] and not verdict['veto'])):
                    raise ValueError('Invalid history decision')
                audits.setdefault(q,{})[t] = verdict
    if {(q,t) for q,ts in audits.items() for t in ts}!={p for p,v in raw.items() if v['ok']}:
        raise ValueError('History did not cover every passing fit')
    timing = dict(fits=len(times),total_ms=round(sum(times),3),
                  p50_p95_ms=np.percentile(times,[50,95]).round(4).tolist() if times else [])
    return audits,timing


def compare(reports,data,raw,audits,correct,pair):
    for q,ts in audits.items():
        for t,v in ts.items():
            if v['pair_veto']!=pair['diagnostics'][q][t]['veto']:
                raise ValueError('Different direct pair decision')
    baseline = pair['treatments']['graph']
    before = original.withheld(raw,audits,'pair_veto')
    after = original.withheld(raw,audits,'veto')
    control = counts(raw,raw,before,correct)
    if control!=baseline['unique_totals'].get('all',baseline['unique_totals']['union']):
        raise ValueError('Different direct fit counts')
    changed = [p for p in raw if before[p]['ok']!=after[p]['ok']]
    abstain = [p for p in raw if raw[p]['ok'] and audits[p[0]][p[1]]['abstain']]
    out = dict(pair=control,history=counts(raw,raw,after,correct),
               changed=changed,unchanged=len(raw)-len(changed),
               lost_true_fits=sum(p in correct for p in changed),
               further_false_fits_blocked=sum(p not in correct for p in changed),
               abstentions=len(abstain),abstained_true=sum(p in correct for p in abstain),
               promotions={})
    for section,report in reports.items():
        old = arm_results(report,data,raw,before,correct)
        new = arm_results(report,data,raw,after,correct)
        totals = dict(schedules=0,changed=0)
        for bank,arms in new.items():
            for mode,row in arms.items():
                for k,v in old[bank][mode].items():
                    if plain(v)!=baseline[section][bank][mode][k]:
                        raise ValueError('Different direct schedule replay')
                row['pair'] = old[bank][mode]['filtered']
                row['history'] = row.pop('filtered')
                totals['schedules'] += 1
                totals['changed'] += row['pair']!=row['history']
                for name in ('raw','pair','history'):
                    for kind in ('true_promotions','false_promotions'):
                        totals.setdefault(name,defaultdict(int))[kind] += row[name][kind]
        out[section] = new
        out['promotions'][section] = totals
    return out


def run(prior):
    folder,out = prior.parent,prior.parent/'context-history.json'
    if out.exists():
        raise FileExistsError(out)
    module = {'context1.json':original,'context_transfer.json':transfer}[prior.name]
    frozen = hashes(prior,module)
    pair,reports,raw,queries,peers,labels = inputs(prior,module,frozen)
    audits,timing = decisions(queries,peers,raw)
    _,correct = transfer.grade_grid(raw,labels)
    data = {x['id']:x for x in queries+peers}
    result = compare(reports,data,raw,audits,correct,pair)
    if hashes(prior,module)!=frozen or module.sources(folder)!=pair['receipt']:
        raise ValueError('Inputs or code changed')
    report = dict(scope=__doc__,hashes=frozen,receipt=pair['receipt'],config=CONFIG,
                  timing=timing,diagnostics=audits,**result)
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(out,sha(out))
    print(json.dumps({k:v for k,v in result.items() if k not in reports}))
    print(timing)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior',type=Path)
    run(**vars(parser.parse_args()))
