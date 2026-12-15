"""Audit E14 against frozen E13 selections; rebuild tables without camera data."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path

E13 = Path(__file__).resolve().parents[1] / 'baselines/object-guided-submaps-20261215'


def read(root, name):
    return json.loads((root / (name + '.json')).read_bytes())


def require(test, name):
    if not test:
        raise ValueError(f'Inconsistent replay: {name}')


def street(root):
    frozen = read(E13, 'roman-dense')
    ids = [r['ids'] for r in frozen['result']['estimates']]
    cap = frozen['budgets']['cold']['bytes']
    results = {}
    for variant in ('street', 'upright', 'ground', 'spacing'):
        r = read(root, variant)
        scores, digest = r.pop('scores'), r.pop('sha256')
        data = json.dumps(r, sort_keys=True, allow_nan=False).encode()
        require(sha256(data).hexdigest() == digest, variant + ' estimates')
        require(0 < r['bytes'] <= r['cap'] == cap, variant + ' cap')
        require([v['ids'] for v in r['rows']] == ids, variant + ' anchors')
        results[variant] = dict(bytes=r['bytes'], cap=cap, scores={})
        for key, s in scores.items():
            if not s['n']:
                require(key.startswith('reference_lidar'), key)
                continue
            errors = s['errors']
            require(s['n'] == len(errors) == len(ids), key)
            passed = sum(m <= .10 and deg <= 5 for m, deg in errors)
            rmse = [sqrt(sum(v*v for v in axis)/len(errors)) for axis in zip(*errors)]
            require(passed == s['passed'] and len(rmse) == 2 and
                    all(isclose(v, w) for v, w in zip(rmse, s['rmse'])), key)
            results[variant]['scores'][key] = dict(cm=round(rmse[0]*100, 2),
                                                    deg=round(rmse[1], 2), passed=passed)
    return results


def indoor(root):
    auto = read(E13, 'auto')
    twin = read(E13, 'twins')
    term = read(E13, 'terminal-adaptive')
    controls = {'alias': read(root, 'alias-baseline'), 'moving': read(root, 'moving-baseline')}
    totals = defaultdict(Counter)
    for group, n in [('moving', 4), ('alias', 18), ('twins', 16), ('terminal', 337)]:
        cases = read(root, group)
        require(len(cases) == n, group)
        for key, row in cases.items():
            c = row['candidate']
            require(0 <= row['bytes'] <= row['cap'], key)
            label = group
            extra = 0
            if group == 'terminal':
                extra = term[key]['bytes']
                eligible = term[key]['dino']['unique'] and term[key]['material']['unique']
                require(eligible == row['eligible'], key)
                ref = term[key]['first'] if eligible else None
                if ref:
                    require(ref['cap'] + extra == row['cap'], key + ' budget')
            elif group == 'twins':
                label = key.split('_')[-1]
                ref = auto[key]['first'] if key in auto else twin[key]['cold']
            elif group == 'moving':
                ref = controls[group][key]['adaptive']
            else:
                label = key.split('-')[-1]
                ref = controls[group][key]
            if group != 'terminal':
                require(row['cap'] == ref['cap'], key + ' budget')
            require(row['bytes'] == extra + (ref['bytes'] if ref else 0), key + ' traffic')
            ix = ref['picks']['tracked'] if ref else None
            require((c is None) == (ix is None), key + ' selection')
            counts = totals[label]
            counts.update(cases=1, bytes=row['bytes'], cap=row['cap'])
            if not c:
                continue
            require(ref['records'][ix]['ids'] == c['ids'], key + ' ids')
            veto = any(side['conflicts'] >= 2 for side in c['checks'])
            weak = c['photo'] < .85
            require(veto == c['veto'] and (veto and weak) == c['combined'], key + ' veto')
            for arm, skip in [('seed', False), ('dense', False), ('local', veto),
                              ('photo', weak), ('combined', veto and weak)]:
                if not skip:
                    outcome = row['seed' if arm == 'seed' else 'T']['outcome']
                    require(outcome in ('correct', 'wrong'), key + ' ungraded')
                    counts[arm + '_' + outcome] += 1
    return dict(totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    summary = dict(kimera=street(args.folder), indoor=indoor(args.folder))
    path = args.folder / 'summary.json'
    if args.save:
        with path.open('x') as out:
            json.dump(summary, out, sort_keys=True, indent=2, allow_nan=False)
            out.write('\n')
    elif path.exists():
        require(read(args.folder, 'summary') == summary, 'summary')
    print(json.dumps(summary, indent=2))
