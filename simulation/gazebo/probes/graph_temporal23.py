"""E23 temporal check: local calibration on first quarter, local scoring on suffix."""
import argparse
import json
from pathlib import Path

import numpy as np
from evo.core import geometry

from full_data import write
from graph_bearing23 import calibrated
from graph_scale23 import evaluate
from graph_trajectory21 import ORDER, associations, read_motion, reference


def suffix(run, target, scales, stride=10):
    idx, truth, _ = target
    stamps = run['t'] - run['t'][0]
    keep = stamps[idx] >= stamps[-1]*.25
    where = np.searchsorted(run['indices'], idx[keep])
    x, y = run['xyz'][idx[keep]], truth[keep]
    a, b = np.where(where[None, :] - where[:, None] == stride)
    if not len(a):
        raise ValueError('Insufficient suffix')
    def length(points):
        return np.linalg.norm(points[b] - points[a], axis=1)
    def score(factor):
        z = factor*x
        R, p, _ = geometry.umeyama_alignment(z.T, y.T, with_scale=False)
        return dict(length_sse=float(np.sum((length(z)-length(y))**2)),
                    shape_sse=float(np.sum((z @ R.T + p - y)**2)))
    return dict(pairs=len(a), nodes=len(x), errors={k: score(s) for k, s in scales.items()})


def run(**args):
    result = evaluate(**args, calibration=calibrated(args['job'], temporal=True))
    suffixes = {}
    for n in ORDER:
        idx = args['job']/'data'/n/'index.json'
        motion = read_motion(args['job'], n, json.loads(idx.read_bytes()))
        ref = reference(args['labels']/(n+'.csv'))
        values = {k: v['scale'] for k, v in result['estimates'][n].items()
                  if k in ('local', 'far', 'both', 'symmetric')}
        suffixes[n] = suffix(motion, associations(motion, ref, 'sparse'),
                             dict(original=1., **values))
    result['suffixes'] = suffixes
    result['suffix_summary'] = {k: {
        label: round(float(np.sqrt(sum(x['errors'][k][label+'_sse'] for x in suffixes.values())/
                                   sum(x[unit] for x in suffixes.values()))), 6)
        for label, unit in [('length', 'pairs'), ('shape', 'nodes')]}
        for k in suffixes[ORDER[0]]['errors']}
    # Exclude controls not calibrated exclusively with the requested prefix.
    for arm in result['results'].values():
        del arm['scores']['transfer'], arm['scores']['e20'], arm['transfer']
    del result['shapes'], result['e20_sha256']
    for estimate in result['estimates'].values():
        del estimate['e20']
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'baseline', 'anchors'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = run(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different diagnostic')
        print('Reproduced E23 temporal results.')
    else:
        write(out, result)
        print('Scored E23 temporal results.')
