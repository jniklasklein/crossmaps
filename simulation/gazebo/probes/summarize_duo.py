"""Aggregate committed two-agent replay outcomes without camera data."""
import argparse
from collections import Counter
import json
from pathlib import Path


def counts(picks):
    votes = Counter(p['outcome'] if p else 'abstain' for p in picks)
    return {k:votes[k] for k in ('correct','wrong','unscored','abstain')}


def collect(cases):
    eligible = [r['results'] for r in cases.values() if r['visits']==2]
    for row in eligible:
        for n in '1234':
            early = row['early'+n]
            for name in ('bounded','balanced'):
                other = row[name+n]
                if (other['bytes'] > early['bytes'] or
                        len(other['targets']) > len(early['targets'])):
                    raise ValueError('Pair budget exceeded')
    full = [row['full']['selected'] for row in eligible]
    stats = {}
    for plan in eligible[0]:
        rows = [r[plan] for r in eligible]
        stats[plan] = dict(
            packets=sum(len(r['targets']) for r in rows),
            **{k:sum(r[k] for r in rows) for k in ('checks','verified','bytes')},
            **counts(r['selected']['duo'] for r in rows))
    variants = {policy:counts(r[policy] for r in full) for policy in full[0]}
    for limit in (.45,.5,.55):
        variants[str(limit)] = counts(p if p and p['repeat']<=limit else None
                                      for p in (r['parallax'] for r in full))
    if variants['0.5']!=variants['duo']:
        raise ValueError('Coverage cutoff mismatch')
    return dict(cases=len(cases),eligible=len(eligible),full_variants=variants,cache=stats)


def summarize(folder):
    result = {}
    for group in ('aria','twins','survey','held','terminal'):
        cases = json.loads((folder/(group+'.json')).read_bytes())['cases']
        result[group] = collect(cases)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    target = args.folder/'summary.json'
    result = summarize(args.folder)
    if args.save:
        with target.open('x') as out:
            json.dump(result,out,indent=2,sort_keys=True,allow_nan=False)
            out.write('\n')
    elif json.loads(target.read_bytes())!=result:
        raise ValueError('Report mismatch')
    for key,r in result.items():
        print(key,r['eligible'],'eligible:',r['cache']['full'])
