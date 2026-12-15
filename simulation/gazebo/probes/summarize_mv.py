"""Audit E13 per-contact byte limits and rebuild the public counts (no raw data)."""
import argparse
from collections import Counter
import json
from pathlib import Path

ARMS = ('geometry', 'tracked', 'graph', 'photo')
SCREENS = ('dino', 'material', 'both')


def read(root, name):
    return json.loads((root / (name + '.json')).read_bytes())


def tally(rows, controls, level, screen=None):
    counts = {arm: Counter(correct=0, wrong=0, unscored=0, abstained=0) for arm in ARMS}
    totals = Counter(contacts=len(rows), eligible=0, cap=0, bytes=0, packets=0, attempts=0)
    for key, case in rows.items():
        limit = controls[key]['results'][level]['bytes']
        totals['cap'] += limit
        if screen:
            sketch = case['bytes']
            assert 0 <= sketch <= limit, key
            totals['bytes'] += sketch
            tests = ('dino', 'material') if screen == 'both' else (screen,)
            # No decisions or packet costs from the out-of-band alias replay.
            if not all(case[test]['unique'] for test in tests):
                for c in counts.values():
                    c['abstained'] += 1
                continue
            row = case[level]
        else:
            sketch = 0
            row = case['cold'] if level == 'first' else case
        totals['eligible'] += 1
        assert 0 <= row['bytes'] <= row['cap'] == limit-sketch, key
        for field in ('bytes', 'packets', 'attempts'):
            totals[field] += row[field]
        for arm, c in counts.items():
            i = row['picks'][arm]
            status = 'abstained' if i is None else row['records'][i]['outcome']
            if status not in c:
                raise ValueError((key, status))
            c[status] += 1
    return dict(totals, **counts)


def summarize(root):
    base = Path(__file__).resolve().parents[1] / 'baselines' / 'object-guided-duo-20261215'
    results = {}
    for family in ('aria', 'twins', 'survey', 'held', 'terminal'):
        control = read(base, family)['cases']
        if (root / (family + '.json')).exists():
            cohort = read(root, family)
            assert set(cohort) == {k for k, v in control.items() if v['visits'] == 2}
            for label in (('gallery', 'turn', 'hold') if family == 'twins' else (family,)):
                rows = {k:v for k,v in cohort.items() if family != 'twins' or k.endswith('_'+label)}
                results[label] = {level:tally(rows, control, level) for level in ('first','early4')}
        else:
            raise FileNotFoundError(family)
        if family in ('survey', 'held', 'terminal'):
            for arm in (('directory','adaptive') if family=='terminal' else ('directory',)):
                rows = read(root, family + '-' + arm)
                assert set(rows) == set(control)
                results[family+'-'+arm] = {
                    level: {s:tally(rows,control,level,s) for s in SCREENS}
                    for level in ('first','early4')}
    for size in ('dense', 'sparse'):
        source = read(root,'roman-'+size)
        graph = source['result']
        assert sum(graph['packet_bytes']) == graph['bytes'] <= source['budgets']['cold']['bytes']
        results['roman-'+size] = dict(
            bytes=graph['bytes'], cap=source['budgets']['cold']['bytes'],
            tracks=graph['primary']['tracks'], proposal=graph['primary']['accepted'],
            checks={name:{k:v for k,v in score.items() if k != 'errors'}
                    for name,score in source['scores'].items()})
    controls = read(root, 'roman-controls')
    assert len(controls)==16 and all(r['result']['bytes']<=r['cap'] for r in controls.values())
    results['street_controls'] = sum(r['result']['primary']['accepted'] for r in controls.values())
    sidecar = read(root,'roman-appearance')
    geom = read(root,'roman-dense')['result']
    assert geom['bytes']+sum(sidecar['sidecar_bytes']) == sidecar['bytes'] <= sidecar['cap']
    assert sidecar['cap'] == results['roman-dense']['cap']
    for mode in ('best','rival'):
        assert geom['primary'][mode]['pairs'] == sidecar[mode]
    results['appearance'] = {key:sidecar[key] for key in ('bytes','cap','available','multi_view')}
    controls = {**read(base, 'twins')['cases'], **read(base,'aria')['cases']}
    for name in ('audit','continuous','stops','auto'):
        report = read(root,name)
        groups = {}
        for key, case in report.items():
            subset = 'aria' if key.startswith('room') else key.split('_')[-1]
            for level,row in case.items():
                assert 0<=row['bytes']<=row['cap']==controls[key]['results'][level]['bytes']
                c = groups.setdefault(subset+'-'+level,Counter())
                c.update(contacts=1,bytes=row['bytes'],cap=row['cap'])
                ix = row['picks']['tracked']
                if ix is None:
                    c['abstained'] += 1
                else:
                    pick = row['records'][ix]
                    assert len(row['support']) == pick['fits']
                    c[pick['outcome']] += 1
                    c.update('fit_'+fit['outcome'] for fit in row['support'])
        results[name] = groups
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--save', action='store_true',help='write summary.json (generated output)')
    args = parser.parse_args()
    summary = summarize(args.folder)
    if args.save:
        with (args.folder/'summary.json').open('w') as out:
            json.dump(summary, out, sort_keys=True, indent=2, allow_nan=False)
            out.write('\n')
    elif summary != read(args.folder,'summary'):
        raise SystemExit('Summary differs from the frozen reports')
    print('E13 budgets and counts checked:', ', '.join(summary))
