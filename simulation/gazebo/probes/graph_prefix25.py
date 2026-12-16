"""E25: bisect streams without loading labels. Fail on any time-travel."""
import argparse
import json
from pathlib import Path

import cv2

from full_data import file_hash, write
from graph_match25 import bank, fit_pairs, load_runs, requests
from graph_stream25 import combine, proofs, replay, thumbnails
from paired_prepare import dumps


def verify(job, lib, raw, received, workers):
    cv2.setNumThreads(1)
    results = job/('received' if received else 'results')
    name = 'raw' if raw else 'online'
    full = json.loads((results/(name+'-frozen.json')).read_bytes())
    all_rows = full['rows']
    _, frames = load_runs(job, raw, received)
    views = thumbnails(job, frames)
    parts = bank(job, raw, frames)
    cutoffs = sorted(c['elapsed_ns'] for c in frames.values())
    checks = []
    for fraction in (.25, .50, .75):
        cutoff = cutoffs[int(fraction*len(cutoffs))]
        available = {k:c for k,c in frames.items() if c['elapsed_ns'] <= cutoff}
        pairs = list(requests(job, available, cutoff, received))
        subset = all_rows[:len(pairs)]
        if [tuple(row['keys']) for row in subset] != pairs:
            raise ValueError('Different retrieval prefix')
        if fraction == .5:
            # Remove all later maps before recomputing the actual geometric fits.
            fits = fit_pairs({k:parts[k] for k in available}, pairs, lib, workers)
            if dumps(combine(fits, {}, available)) != dumps([dict(r,rgbd=None) for r in subset]):
                raise ValueError('Later map changed an earlier fit')
        events = proofs(subset, available, {k:views[k] for k in available})
        pred = replay(subset, events, available)
        for key in ('events','factors','samples'):
            if dumps(pred[key]) != dumps([r for r in full[key] if r['at'] <= cutoff]):
                raise ValueError('Replay prefix mismatch in '+key)
        checks.append(dict(frames=len(available), requests=len(subset), proofs=len(events),
                           factors=len(pred['factors']), relative=len(pred['samples']),
                           refitted=fraction == .5))
    return dict(raw=raw, frozen=file_hash(results/(name+'-frozen.json')), checks=checks)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('lib', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--received', action='store_true')
    cli.add_argument('--workers', type=int, default=3)
    args = vars(cli.parse_args())
    out = args.pop('out')
    write(out, [verify(raw=raw, **args) for raw in (False, True)])
