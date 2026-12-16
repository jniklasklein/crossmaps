"""E25 diagnostic: separate geometry used by the matcher from wheel factors.

Use only the nominal arm's already released decisions. An identical pose
offset holds from level centre to measured camera on both motion paths.
No alignment, endpoint or confidence is transferred from a future release.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from graph_current25 import current
from graph_match25 import load_runs
from graph_stream25 import replay
from paired_prepare import dumps


def diagnostic(job, received):
    dest = job/('received' if received else 'results')
    runs, frames = load_runs(job, False, received)
    _, original = load_runs(job, True, received)
    for k,c in frames.items():
        if (original[k]['elapsed_ns'] != c['elapsed_ns'] or
                not np.allclose(original[k]['level_camera'],c['level_camera'],atol=1e-8,rtol=0.)):
            raise ValueError('Different camera centre or lever arm')
    source = dest/'raw-frozen.json'
    nominal = json.loads(source.read_bytes())
    if not nominal['raw'] or file_hash(dest/'blind.json') != nominal['order']:
        raise ValueError('Expected nominal proof history')
    parent = file_hash(source)
    events, rows = nominal['events'], nominal['rows']
    result = replay(rows,events,frames)
    if result['factors'] != nominal['factors']:
        raise ValueError('Changed associations')
    now = current(runs,frames,result['samples'])
    cutoff = sorted(c['elapsed_ns'] for c in frames.values())[len(frames)//2]
    less = {k:c for k,c in frames.items() if c['elapsed_ns'] <= cutoff}
    prefix = replay([r for r in rows if r['keys'][0] in less],
                    [e for e in events if e['at'] <= cutoff],less)
    if dumps(prefix['samples']) != dumps([s for s in result['samples'] if s['at'] <= cutoff]):
        raise ValueError('Future factor changed a previously released sample')
    stop = {n: np.searchsorted(v['elapsed'],cutoff,side='right') for n,v in runs.items()}
    truncated = {n:{k:run[k][:stop[n]] for k in ('elapsed','body','t')} for n,run in runs.items()}
    if dumps(current(truncated,less,prefix['samples'])) != dumps([s for s in now if s['at']<=cutoff]):
        raise ValueError('Future motion changed a current pose')
    write(dest/'split-frozen.json',dict(result,source=parent,current=now))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('--received', action='store_true')
    diagnostic(**vars(cli.parse_args()))
