"""Aggregate E6 without artifacts from the number of duplicate certificates.

The web explorer includes only the aggregate. Use --check to detect a stale
copy; no paths, recordings or capture-level data are needed by the site.
"""
import argparse
import json
from pathlib import Path

SHAPES = ('sparse','full','diamond','ring','tail','chain','star','negative')
GUARDS = ('raw','depth','scene','union')
CHECKS = ('two','triangle','cycle','apart','joint')


def aggregate(report):
    assert report['fields'] == ['right','wrong','mixed','clean','contaminated',
                                'miss','false_link','has_right','pick_right']
    assert len(report['cuts']) == 77
    assert {(d['scale'],d['seed']) for d in report['draws']} == (
        {(s,k) for s in (1,2) for k in range(10)} | {(0,0)})
    assert len(report['draws']) == 21
    data = {}
    for d in report['draws']:
        assert len(d['scores']) == len(report['cuts'])
        for cut,scores in zip(report['cuts'],d['scores']):
            n = len(cut['kept'])
            groups = [cut['shape']]
            if 0<n<6:
                groups.append('sparse')
            for group in groups:
                tag = str(d['scale'])+'/'+group
                dest = data.setdefault(tag,dict(n=0,k=0))
                dest['n'] += 1
                dest['k'] += n
                for rank in ('image','range'):
                    for g in GUARDS:
                        for c in CHECKS:
                            key = f'{rank}/{g}/{c}'
                            v = scores[key]
                            right,wrong,mixed,clean,bad,miss,absent,found,pick = v
                            assert clean+bad+miss == n and 0<=absent<=6-n
                            assert 0<=clean<=pick<=found<=min(right,n-miss)
                            assert bad+absent<=wrong+mixed
                            assert all(x>=0 for x in v)
                            if c!='two':
                                parent = scores[f'{rank}/{g}/two']
                                assert all(v[i]<=parent[i] for i in [0,1,2,6,7])
                            sums = dest.setdefault(key,[0]*len(v))
                            dest[key] = [a+b for a,b in zip(sums,v)]
    assert set(data)=={str(i)+'/'+k for i in range(3) for k in SHAPES}
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--check',type=Path)
    args = parser.parse_args()
    data = aggregate(json.loads(args.report.read_bytes()))
    block = 'const sparseData = '+json.dumps(data,separators=(',',':'))+';'
    if args.check:
        if block not in args.check.read_text():
            raise SystemExit('E6 figures differ from replay')
        print('All E6 summary cells match the paired replay.')
    else:
        print(block)
