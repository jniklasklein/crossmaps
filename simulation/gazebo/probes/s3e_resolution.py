"""Post-hoc E9 depth resolution diagnostic, not a new decision policy.

Run SGBM at native raster size, with twice the disparity range and bf.
Keep its block size, speckle filters and 1 px reciprocal test in *working*
pixels. This halves the angular tolerance, so it is not pure quantization.
Use even rows and columns on the original rays. Never rerank or promote.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from s3e_adapter import ROBOTS, connect, inventory, packets, pair_indices
from s3e_range import _range
import s3e_replay as e9
from s3e_stereo import Stereo


def full_resolution(path):
    s = Stereo(path)
    fs = cv.FileStorage(str(path), cv.FILE_STORAGE_READ)
    try:
        k, d, k2, d2, r, p = (fs.getNode(key).mat() for key in
                              ("LEFT.K", "LEFT.D", "RIGHT.K", "RIGHT.D", "RIGHT.R", "RIGHT.P"))
    finally:
        fs.release()
    a, b, *_ = cv.stereoRectify(k, d, k2, d2, s.raw_size, r, p[:, 3]*1e-3,
                               flags=cv.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=s.size)
    s.K[:2] *= 2
    s.size = s.raw_size
    s.maps = [cv.initUndistortRectifyMap(K, D, R, s.K, s.size, cv.CV_16SC2)
              for K, D, R in ((k, d, a), (k2, d2, b))]
    s.bf *= 2
    s.disparities *= 2
    s.matcher.setNumDisparities(s.disparities)
    return s


def coverage(depth, cap):
    return dict(valid=float(np.mean(depth > 0)),
                in_range=float(np.mean((depth > .15) & (depth < (cap or np.inf)))))


def rebuild(bag, calibration, agent, frames, cap):
    selected = {f['stamp_ns']: f for f in frames if f['robot_id'] == ROBOTS[agent]}
    s = full_resolution(calibration / (agent.lower() + '.yaml'))
    rows = []
    with connect(bag) as db:
        left, right, _ = inventory(db, agent)
        pairs = [(left[i], right[j]) for i, j in pair_indices(
            [t for t, _ in left], [t for t, _ in right]) if left[i][0] in selected]
        # Restrict decoding to images at the original 251 exposures.
        for ts, _, a, b, _ in packets(db, (*zip(*pairs), [])):
            f = selected.pop(ts)
            rgb, depth, _ = s.compute(a, b)
            if (not np.array_equal(f['rgb'], rgb[::2, ::2])
                    or not np.array_equal(f['K'][:2]*2, s.K[:2])):
                raise ValueError('Mismatched rays for '+f['id'])
            old = coverage(f['depth'], cap)
            f['depth'] = depth[::2, ::2].copy()
            rows.append((old, coverage(f['depth'], cap)))
    if selected or not rows:
        raise ValueError('Missing stereo samples for '+agent)
    print(agent, len(rows), 'depths recomputed', flush=True)
    return rows


def paired(before, grid):
    old = {tuple(r['pair']): r for r in before}
    if list(old) != list(grid) or len(old) != len(before):
        raise ValueError('Different or duplicate pair schedule')
    return dict(control_verified=sum(r['ok'] for r in before),
                control_rejected=Counter(r['reason'] for r in before if not r['ok']),
                gained=[k for k in grid if not old[k]['ok'] and grid[k]['ok']],
                lost=[k for k in grid if old[k]['ok'] and not grid[k]['ok']],
                **e9.diagnostics(grid, grid))


def run(folder, bag, calibration, control, out, workers=5):
    ref = json.loads(control.read_text())
    code = e9.policy()
    cap = ref['max_verification_depth_m']
    if (out.exists() or cap not in (8, None)
            or ref['verifier'] != e9.ev.VERIFY
            or any(ref['code'].get(k) != v for k, v in code.items())):
        raise ValueError('Expected 8 m or uncapped reference and fresh output')
    frames = e9.load(folder)
    ids = {f['id']: i for i, f in enumerate(frames)}
    if (ids.keys() != ref['inputs'].keys() or any(
            f[k] != v for f in frames for k, v in ref['inputs'][f['id']].items())):
        raise ValueError('Different capture or feature inventory')
    local = [(frames[i]['id'], frames[j]['id']) for i, j in e9.adjacent(frames)]
    cross = [tuple(row['pair']) for row in ref['all_observations']['pairs']]
    print(len(frames), len(local), len(cross), flush=True)
    with e9.ev.worker_settings(len(frames)), _range(cap):
        with ThreadPoolExecutor(3) as pool:
            tasks = [pool.submit(rebuild, bag, calibration, name, frames, cap) for name in ROBOTS]
            coverage_rows = [r for t in tasks for r in t.result()]
        checks = [(ids[q], ids[t]) for q, t in local + cross]
        results = e9.verify(frames, checks, workers)
        def grid(pairs):
            return {(q, t): results[ids[q], ids[t]] for q, t in pairs}
        tests = grid(cross)
        audit = e9.depth_audit(frames, cross, tests, workers)
        baseline = ref['all_observations']['depth_audit']
        if [tuple(r['pair']) for r in baseline['sample']] != [r['pair'] for r in audit['sample']]:
            raise ValueError('Different audit sample')
        summary = dict(scope=__doc__, captures=len(frames), control_sha256=e9.ev.sha(control),
                       median_pixel_coverage={name:{k:float(np.median([r[i][k] for r in coverage_rows]))
                                                    for k in ('valid', 'in_range')}
                                              for i, name in enumerate(('control', 'native'))},
                       local=paired(ref['local_pairs'], grid(local)),
                       cross=paired(ref['all_observations']['pairs'], tests),
                       depth_audit=dict(seed=audit['seed'], size=len(audit['sample']),
                                        control=baseline['totals'], native=audit['totals']))
    if code != e9.policy():
        raise ValueError('Changed verifier')
    with out.open('x') as stream:
        json.dump(e9.ev.plain(summary), stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write('\n')
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'bag', 'calibration', 'control', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--workers', type=int, default=5)
    run(**vars(parser.parse_args()))
