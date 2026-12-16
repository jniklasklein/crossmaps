"""E23 post-hoc check: use parallax instead of differencing two depth values."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from full_data import write
from graph_scale23 import estimate, evaluate, votes
from paired_prepare import CAMERA_FLU


def ray_step(a, b, d, ca, cb, near=True, floor=.2):
    if len(a) < 3 or np.linalg.norm(d) < 1.:
        return None
    # Keep one metric observation; the other supplies only its ray direction.
    left, right = a-ca, b-cb
    use_left = np.linalg.norm(left, axis=1) > np.linalg.norm(right, axis=1)
    ray = np.where((use_left == near)[:, None], left, right)
    norm = np.linalg.norm(ray, axis=1)
    if np.any(norm <= 0):
        raise ValueError('Missing depth')
    ray = ray / norm[:, None]
    perp = d - (ray @ d)[:, None]*ray
    keep = np.linalg.norm(perp, axis=1) >= floor*np.linalg.norm(d)
    if keep.sum() < 3:
        return None
    u, v, h, r = a[keep], b[keep], perp[keep], ray[keep]
    diff = v-u
    diff -= (diff*r).sum(axis=1)[:, None]*r
    excess = (diff*h).sum(axis=1)/(h*h).sum(axis=1)
    good = ((np.abs(excess) <= .25) &
            (np.linalg.norm(diff - excess[:, None]*h, axis=1) <= .15))
    if good.sum() < 3 or min(pdist(u[good]).max(), pdist(v[good]).max()) < .4:
        return None
    return float(1-np.median(excess[good]))


def calibrated(job, temporal=False):
    def measure(run, points, desc, index):
        # Recover optical centres including lever arm at every sampled frame.
        with np.load(job/'data'/run['owner']/'motion.npz', allow_pickle=False) as data:
            pose = data['T_local_camera']
            if not np.allclose((pose @ CAMERA_FLU)[:, :3, 3], run['xyz']):
                raise ValueError('Different body motion')
            cam = pose[:, :3, 3]
        def collect(near=True, floor=.2, shuffle=False):
            def step(a, b, d, i, j):
                return ray_step(a, b, d, cam[i], cam[j], near, floor)
            return votes(run, points, desc, index, shuffle, step)
        good = collect()
        t = run['t'] - run['t'][0]
        if temporal:
            distant = collect(near=False)
            def early(rows):
                return estimate([r for r in rows if t[r[1]] < .25*t[-1]])
            def mean(x, y):
                return dict(scale=(x['scale']+y['scale'])/2)
            return dict(local=early(good), far=early(distant),
                        both=early(votes(run, points, desc, index)),
                        symmetric=mean(early(good), early(distant)),
                        full_symmetric=mean(estimate(good), estimate(distant)))
        return dict(local=estimate(good), far=estimate(collect(near=False)),
                    quarter=estimate([r for r in good if t[r[1]] < .25*t[-1]]),
                    stronger=estimate(collect(floor=.4)), shuffled=estimate(collect(shuffle=True)))
    return measure


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'work', 'labels', 'baseline', 'anchors'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', type=Path)
    g.add_argument('--out', type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args, calibration=calibrated(args['job']))
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different diagnostic')
        print('Reproduced E23 bearing results.')
    else:
        write(out, result)
        print('Scored E23 bearing results.')
