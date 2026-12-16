"""E16 label-side selection. Only opaque pair keys go to the image runners."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from kimera_score import reference
from paired_metrics import eligible, gravity, grade, heading_bins
from paired_objects import read_run
from paired_prepare import dumps, ORDER


def make(root, labels, names):
    if list(names) != [n for n in ORDER if n in names] or len(names) < 2:
        raise ValueError('Use the official run order without repeats')
    streams = []
    known = {}
    manifest = {}
    for name in names:
        run = read_run(root, name)
        file = labels / (name + '.csv')
        ref = reference(file)
        rows = []
        for c in run['centres']:
            pose = ref.at(c['t'])
            if pose is not None:
                known[c['key']] = gravity(pose)
            rows.append(dict(key=c['key'], t=c['t'], tracks=len(c['objects']),
                             labelled=pose is not None))
        streams.append(run['centres'])
        manifest[name] = dict(local=run['local'], samples=run['samples'], path_m=run['path_m'],
                              sha256=run['sha256'], track_hash=run['track_hash'],
                              labels=sha256(file.read_bytes()).hexdigest(), centres=rows)
    selected, missing, total, near = [], 0, 0, 0
    for target, source in combinations(streams, 2):
        for a in target:
            for b in source:
                i, j = a['key'], b['key']
                total += 1
                if i not in known or j not in known:
                    missing += 1
                    continue
                truth = np.linalg.inv(known[i]) @ known[j]
                if np.linalg.norm(truth[:3, 3]) <= 10:
                    near += 1
                if eligible(truth, a['K'], b['K']):
                    selected.append(dict(keys=[i, j], distance=grade(truth, None)['distance'],
                                         yaw=grade(truth, None)['yaw'],
                                         nonempty=bool(a['objects'] and b['objects'])))
    if not selected:
        raise ValueError('No eligible pairs')
    return dict(runs=manifest, total=total, unknown=missing, near=near, selected=selected), known


def main(root, labels, out, names):
    cohort, _ = make(root, labels, names)
    requests = [r['keys'] for r in cohort['selected']]
    out.mkdir()
    with (out / 'pairs.json').open('x') as stream:
        stream.write(dumps(requests)+'\n')
    with (out / 'cohort.json').open('x') as stream:
        stream.write(json.dumps(cohort, indent=2, allow_nan=False)+'\n')
    print({k: cohort[k] for k in ('total', 'unknown', 'near')})
    print(heading_bins([dict(ok=r['nonempty'], yaw=r['yaw']) for r in cohort['selected']]))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('labels', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--names', nargs='+', choices=ORDER, default=ORDER)
    main(**vars(cli.parse_args()))
