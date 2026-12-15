"""Audit E15's lossless predictions, grades and per-encounter budgets."""
import argparse
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(f'Inconsistent E15 evidence: {label}')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    table = {}
    files = sorted(folder.glob('*-score.json'))
    cases = {'apart', 'crossing', 'avenue', 'avenue_next', 'demo'}
    check({f.name for f in files} == {f'{c}-score.json' for c in cases}, 'incomplete replay')
    for path in files:
        score = json.loads(path.read_bytes())
        key = score['case']
        check(path.name == f'{key}-score.json', key)
        check(digest(folder / 'handeye.json') == score['calibration'], key)
        if key == 'demo':
            continue
        check(set(score['scores']) == {'landmark', 'direct'}, key)
        row = {}
        owner = None
        for arm, variants in score['scores'].items():
            f = folder / f'{key}-{arm}.json'
            check(digest(f) == score['predictions'][f.name], f.name)
            trial = json.loads(f.read_bytes())
            check(trial['arm'] == arm and trial['case'] == key, key)
            check(set(variants) == {'motion', 'original', 'lidar_sensitivity'}, key)
            r = trial['result']
            check(0 <= r['bytes'] <= trial['cap'] == 22528921, key)
            if owner is not None:
                check(owner == trial['inputs'], key)
            owner = trial['inputs']
            if arm == 'direct':
                check(r['directory_bytes'] + r['control_bytes'] + r['evidence_bytes']
                      == r['bytes'], key)
                coverage = json.loads((folder / f'{key}-coverage.json').read_bytes())
                checked = sum('payload' in x for x in r['attempts'])
                check(checked == coverage['checked'] == len(r['rows']) + sum(r['failures'].values()), key)
                check(0 <= coverage['checked_aligned'] <= checked <= 48, key)
            out = dict(bytes=r['bytes'], selected=len(r['rows']))
            for name, result in variants.items():
                points = [e for e in result['errors'] if e is not None]
                check(len(result['errors']) == len(r['rows']), key)
                check(len(points) == result['scored'] == len(r['rows']) - result['unknown'], key)
                n = sum(m <= .10 and deg <= 5 for m, deg in points)
                check(n == result['passed'], key)
                if points:
                    check(len(result['rmse']) == 2, key)
                    for col, value in zip(zip(*points), result['rmse']):
                        check(isclose(sqrt(sum(x*x for x in col)/len(col)), value), key)
                else:
                    check(result['rmse'] is None, key)
                out[name] = {k: v for k, v in result.items() if k != 'errors'}
            row[arm] = out
        table[key] = row
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder), indent=2, allow_nan=False))
