"""E26 scoring only. No prediction or selection before all seals validate."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from graph_assess25 import evaluate, recent
from graph_match25 import load_runs
from kimera_score import reference
from paired_metrics import eligible, gravity
from paired_prepare import ORDER


def load_seal(folder):
    seal = json.loads((folder/'seal.json').read_bytes())
    for name,h in seal['hashes'].items():
        if file_hash(folder/(name+'.json'))!=h:
            raise ValueError('Different prediction: '+name)
    return seal


def summarize(pred, result):
    pairs, times = set(), {}
    for e in result['proof_details']:
        if e['ok']:
            key = ':'.join(sorted(e['lane']))
            pairs.add(key)
            times.setdefault(key,round(e['seconds'],3))
    cost = pred['cost']
    comp = result['components']
    return dict(cost=cost, requested=len(pred['rows']), eligible_requested=result['accessible'],
                eligible_any_fit=result['correct_retrieved'],
                first=result['first'], proofs=result['proofs'], factors=result['factors'],
                good_pairs=len(pairs), proved_pairs=len({
                    tuple(sorted(e['lane'])) for e in result['proof_details']}),
                first_correct_s=times, median_s=float(np.median(list(times.values()))) if times else None,
                bytes_per_good_pair=round(cost['bytes']/len(pairs)) if pairs else None,
                component=max(len(c['names']) for c in comp),
                sparse=comp[0]['sparse'] if len(comp)==1 else None,
                dense=comp[0]['dense'] if len(comp)==1 else None)


def score(job, labels, folders):
    seals = [load_seal(folder) for folder in folders]
    runs, frames = load_runs(job,False,True)
    for seal in seals:
        for name in ('blind.json','raw-frozen.json','raw.json','rgbd.json'):
            if file_hash(job/'received'/name)!=seal['inputs'][name]:
                raise ValueError('Changed source '+name)
    refs = {n:reference(labels/(n+'.csv')) for n in ORDER}
    known = {}
    for key,c in frames.items():
        pose = refs[c['name']].at(c['t'])
        if pose is not None:
            known[key] = gravity(pose)
    cohort = [(q,k) for a,b in combinations(ORDER,2)
              for q,k in product(runs[a]['ids'],runs[b]['ids'])
              if q in known and k in known and eligible(
                  np.linalg.inv(known[q])@known[k],frames[q]['K'],frames[k]['K'])]

    report = dict(eligible=len(cohort),seals=seals,
                  references={n:file_hash(labels/(n+'.csv')) for n in ORDER}, arms={})
    controls = [folder/'window-128.json' for folder,seal in zip(folders,seals)
                if 'window-128' in seal['hashes']]
    control = json.loads(controls[0].read_bytes())['current'] if controls else []
    for folder,seal in zip(folders,seals):
        for key in seal['hashes']:
            if key in report['arms']:
                raise ValueError('Duplicate arm')
            pred = json.loads((folder/(key+'.json')).read_bytes())
            result = evaluate(pred,runs,refs,known,cohort)
            record = summarize(pred,result)
            record['recent'] = recent(pred['current'],known,refs)
            if control:
                common = [[],[]]
                for a,b in zip(control,pred['current'],strict=True):
                    if any(a[k]!=b[k] for k in ('keys','at','t','age','peer')):
                        raise ValueError('Different release clock')
                    if a['T'] is not None and b['T'] is not None:
                        common[0].append(a)
                        common[1].append(b)
                record['matched_window_128'] = [
                    recent(items,known,refs)['estimates'] for items in common]
            report['arms'][key] = record
            print(key,record['good_pairs'],record['proofs'],record['component'],
                  (record['sparse'] or {}).get('rms_m'), flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('labels',type=Path)
    cli.add_argument('folders',type=Path,nargs='+')
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--out',type=Path)
    group.add_argument('--check',type=Path)
    args = cli.parse_args()
    result = score(args.job,args.labels,args.folders)
    if args.check:
        saved = json.loads(args.check.read_bytes())
        # Wall time, peak RSS and the local cache layout are run metadata.
        if (result['arms']!=saved['arms'] or result['references']!=saved['references']
                or result['eligible']!=saved['eligible']):
            raise ValueError('Changed scores')
    else:
        write(args.out,result)
