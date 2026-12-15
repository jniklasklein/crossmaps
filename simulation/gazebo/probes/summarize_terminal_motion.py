"""Audit E7 receipts and emit the aggregate for the portable research handout."""
import argparse
import json
from pathlib import Path

ARMS = ('union/apart', 'union/camera', 'union/uncertain', 'coherent/apart',
        'union/long', 'coherent/flat', 'coherent/uncertain', 'coherent/wide', 'coherent/long')


def has_alternative(edge, contacts):
    """Scoring only: can true meetings give this link an independent path?"""
    seen = {edge[0]}
    while True:
        before = len(seen)
        for pair in contacts:
            if pair!=edge and seen.intersection(pair):
                seen.update(pair)
        if before==len(seen):
            return edge[1] in seen


def summarize(folder):
    main, even, odd = (json.loads((folder/f'{name}.json').read_bytes())
                       for name in ('replay','audit0','audit1'))
    cohorts = {str(s): [d for d in main['draws'] if d['scale']==s] for s in range(3)}
    cohorts['audit'] = sorted(even['draws']+odd['draws'],key=lambda d:d['seed'])
    for audit in (even,odd):
        if any(audit[k]!=main[k] for k in ('fields','code','links','cuts')):
            raise ValueError('Different source or controls')
    result = {}
    for series, draws in cohorts.items():
        seeds = [0] if series=='0' else list(range(10,20) if series=='audit' else range(10))
        if [d['seed'] for d in draws]!=seeds or any(d['scale']!=int(series if series!='audit' else '1') for d in draws):
            raise ValueError('Wrong noise draws')
        for d in draws:
            for c,t in zip(main['cuts'],d['scores'],strict=True):
                k = len(c['kept'])
                shape = 'full' if k==6 else 'sparse' if k else 'empty'
                row = result.setdefault(series+'/'+shape,dict(n=0,k=0,eligible=0))
                row['n'] += 6
                row['k'] += k
                real = sum(1<<main['links'].index(edge) for edge in c['kept'])
                cycle = sum(1<<main['links'].index(edge) for edge in c['kept']
                            if has_alternative(edge,c['kept']))
                row['eligible'] += cycle.bit_count()
                if len(t)!=96:
                    raise ValueError('Incomplete arms')
                for v in t.values():
                    _,_,_,clean,contested,miss,false,has_right,r,w = v
                    if (clean+contested+miss!=k or r&w or (r|w)>63 or r & ~real or
                            (w & ~real).bit_count()!=false or (r|w).bit_count()!=k-miss+false
                            or not clean<=r.bit_count()<=has_right):
                        raise ValueError('Invalid decision masks')
                for rank in ('image','range'):
                    base = t[rank+'/union/apart'][8]
                    for arm in ARMS:
                        key = rank+'/'+arm
                        r,w = t[key][-2:]
                        # Cases with a different correct/wrong/defer outcome vs
                        # the same radius, not necessarily different fit IDs.
                        twin = key.replace('/long','/wide').replace('/uncertain','/flat')
                        a,b = t[twin][-2:]
                        metrics = [r,w,base & ~r,w & ~real,(r^a)|(w^b),r & cycle]
                        counts = row.setdefault(key,[0]*len(metrics))
                        for j,m in enumerate(metrics):
                            counts[j] += m.bit_count()
    return json.dumps(result,separators=(',',':'),sort_keys=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--check',type=Path)
    args = p.parse_args()
    declaration = 'const motionData = '+summarize(args.folder)+';'
    if args.check:
        if args.check.read_text().count(declaration)!=1:
            raise SystemExit('E7: stale or missing motionData')
        print('Verified E7 replay and audit against handout data.')
    else:
        print(declaration)
