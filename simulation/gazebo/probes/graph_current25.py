"""E25: propagate last agreed peer centre to the most recent released exposure.
No interpolation using a future knot. This measures a replay, not robots
operating at the same physical time. No labels and no feedback to alignment.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from graph_match25 import load_runs
from paired_metrics import gravity


def current(runs, frames, samples):
    out = []
    for sample in samples:
        at = sample['at']
        a,b = sample['keys']
        p = frames[b]
        if frames[a]['elapsed_ns'] != at or p['elapsed_ns'] > at:
            raise ValueError('Unreleased reference centre')
        run = runs[p['name']]
        i = int(np.searchsorted(run['elapsed'], at, side='right'))-1
        if i < p['index']:
            raise ValueError('Unreleased peer')
        age = at-int(run['elapsed'][i])
        # Drop aged readings from the current-pose diagnostic, but count them.
        T = None
        if sample['T'] is not None and age <= 500_000_000:
            delta = np.linalg.inv(p['level']) @ gravity(run['body'][i])
            T = sample['T'] @ delta
        out.append(dict(keys=[a,b], at=at, age=age, peer=p['name'],
                        t=int(run['t'][i]), T=T))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('--received', action='store_true')
    args = cli.parse_args()
    folder = args.job/('received' if args.received else 'results')
    for raw, arm in enumerate(('online', 'raw')):
        run, frames = load_runs(args.job, bool(raw), args.received)
        path = folder/(arm+'-frozen.json')
        data = json.loads(path.read_bytes())
        if data['raw'] != bool(raw):
            raise ValueError('Different arm')
        rows = current(run, frames, data['samples'])
        write(folder/(arm+'-current.json'), dict(source=file_hash(path), rows=rows))
