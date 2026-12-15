"""Cross-check E8 against E7, report bridge vs cycle recovery and cost."""
import argparse
import json
from pathlib import Path

from summarize_terminal_motion import has_alternative

FOLDER = Path(__file__).resolve().parents[1]/'baselines/object-guided-uncertainty-20261215'
KEYS = ('loop','direct','dino','reuse','passive','active','passive_rgbd','active_rgbd',
        'passive_any','active_any','passive_bundle','active_bundle')


def summarize(file):
    report = json.loads(file.read_bytes())
    original = {}
    for src in ('replay','audit0','audit1'):
        prior = json.loads((FOLDER/f'{src}.json').read_bytes())
        if prior['cuts']!=report['cuts'] or prior['links']!=report['links']:
            raise ValueError('Different cuts')
        for d in prior['draws']:
            original[d['scale'],d['seed']] = d['scores']
    result = {}
    for d in report['draws']:
        s = 'audit' if d['seed']>=10 else str(d['scale'])
        ref = original.pop((d['scale'],d['seed']))
        for c,trial,b in zip(report['cuts'],d['scores'],ref,strict=True):
            kept = c['kept']
            shape = 'full' if len(kept)==6 else 'sparse' if kept else 'empty'
            real = sum(1<<report['links'].index(edge) for edge in kept)
            bridge = sum(1<<report['links'].index(edge) for edge in kept
                         if not has_alternative(edge,kept))
            for rank in ('image','range'):
                for regime in ('full','cold'):
                    data = trial[rank+'/'+regime]
                    if set(data)!=set(KEYS):
                        raise ValueError('Missing policy')
                    if regime=='full' and data['loop'][:2]!=b[rank+'/coherent/uncertain'][-2:]:
                        raise ValueError('E7 outcome mismatch')
                    key = '/'.join((s,shape,rank,regime))
                    row = result.setdefault(key,dict(n=0,k=0,bridge=0))
                    row['n'] += 6
                    row['k'] += len(kept)
                    row['bridge'] += bridge.bit_count()

                    for arm,values in data.items():
                        right,wrong,tries,fetch,volume,no_fit,no_cert,veto,checks = values
                        if (right & wrong or right & ~real or wrong>63 or
                                not 0<=fetch<=tries<=6 or not tries<=checks<=4*tries or
                                (regime=='cold' and tries!=fetch)):
                            raise ValueError('Impossible cost or decision mask')
                        control = data[arm.replace('active','passive')]
                        if tries!=control[2]:
                            raise ValueError('Unequal request budgets')
                        if arm.startswith(('active','passive')):
                            r,w = data['reuse'][:2]
                            if ((r & ~right) or (w & ~wrong) or
                                    (right^r).bit_count()+(wrong^w).bit_count()+no_fit+no_cert+veto!=tries):
                                raise ValueError('Unexplained extra decision')
                        new = (right & ~control[0]).bit_count()
                        lost = (control[0] & ~right).bit_count()
                        metrics = [right.bit_count(),wrong.bit_count(),(right&bridge).bit_count(),
                                   (wrong&~real).bit_count(),tries,fetch,volume,checks,new,lost]
                        counts = row.setdefault(arm,[0]*len(metrics))
                        for j,m in enumerate(metrics):
                            counts[j] += m
    if original:
        raise ValueError('Missing draws')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--check',type=Path)
    args = p.parse_args()
    declaration = 'const activeData = '+json.dumps(summarize(args.file),separators=(',',':'),sort_keys=True)+';'
    if args.check:
        if args.check.read_text().count(declaration)!=1:
            raise SystemExit('E8: stale or missing activeData')
        print('All E8 counts and costs agree with the saved replay.')
    else:
        print(declaration)
