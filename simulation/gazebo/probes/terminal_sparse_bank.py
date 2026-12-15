"""E6. Freeze context decisions and two-fit certificates BEFORE joining terminal truth.

Reuse checks only because the sensor evidence is identical. Context caching is
valid for whole-visit removal only: no eligible extra view may cross visits.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import time

import cv2
import numpy as np

import terminal_data as td
from terminal_eval import CACHE, CONFIG, context, episodes, read_grid, sha
from terminal_drift import drift
from collab_context_history import RADIUS_M
from maze_context_depth import RADIUS

CASES = [(0, 0)] + [(s, k) for k in range(10) for s in (1, 2)]


def separation(views):
    gap = min(np.linalg.norm(a['T_local_camera'][:3,3] - b['T_local_camera'][:3,3])
              for a,b in combinations(views, 2)
              if a['robot_id'] == b['robot_id'] and a['index']//16 != b['index']//16)
    if gap <= max(RADIUS, RADIUS_M):
        raise ValueError('Context crosses visits; recompute separately per cut')
    return float(gap)


def freeze(frames, grid, scale, seed):
    shifted = drift(frames, seed, scale)
    gap = separation(shifted)
    veto = context(shifted, grid)
    by_id = {f['id']:f for f in shifted}
    idx = {key:i for i,key in enumerate(by_id)}
    lanes = defaultdict(dict)
    for q,t in veto:
        lane = by_id[q]['robot_id'], by_id[t]['robot_id']
        lanes[lane][q,t] = grid[q,t]
    records = []
    for lane, bank in lanes.items():
        views = [dict(f) for f in shifted if f['robot_id'] in lane]
        for first, last, active, _ in episodes(views, CONFIG, bank):
            if not active:
                continue
            # Reranking can reverse the order only within the same query.
            # The trigger determines the certificate transform.
            orders = [(first,last)]
            if first[0] == last[0]:
                reverse, = episodes(views, CONFIG, {p:bank[p] for p in (last,first)})
                if not reverse[2]:
                    raise ValueError('Asymmetric confirmation')
                orders.append((last,first))
            for a,b in orders:
                q,t = b
                T = by_id[t]['T_local_camera'] @ grid[b]['T_target_source'] @ np.linalg.inv(
                    by_id[q]['T_local_camera'])
                guards = [g for g in ('depth','scene') if veto[a][g] or veto[b][g]]
                records.append([[idx[k] for k in a+b], T.tolist(), guards])
    a,b = (np.stack([f['T_local_camera'] for f in seq]) for seq in (frames,shifted))
    angle = np.degrees(np.arccos(np.clip(((a[:,:3,:3]*b[:,:3,:3]).sum((1,2))-1)/2,-1,1)))
    return dict(scale=scale, seed=seed, gap_m=gap,
                xy_m=float(np.sqrt(((a[:,:2,3]-b[:,:2,3])**2).sum(1).mean())),
                yaw_deg=float(np.sqrt((angle**2).mean())), records=records)


def provenance(folder):
    files = [Path(__file__),folder/CACHE,Path(td.__file__)]
    files += [Path(__file__).with_name('terminal_'+s+'.py') for s in ('drift','eval')]
    hashes = {p.name:sha(p) for p in files}
    import hashlib
    for name in ('features','captures'):
        hashes[name] = hashlib.sha256(''.join(sha(p) for p in sorted(
            (folder/name).glob('*.npz'))).encode()).hexdigest()
    return hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True)
    identity = provenance(args.folder)
    frames = td.load(args.folder)
    grid = read_grid(args.folder, frames)
    for scale, seed in CASES[args.offset::args.stride]:
        start = time.monotonic()
        result = freeze(frames, grid, scale, seed)
        if provenance(args.folder) != identity:
            raise ValueError('Changed inputs')
        with (args.out/f'bank-{scale}-{seed}.json').open('x') as out:
            json.dump(dict(inputs=identity, **result), out, allow_nan=False)
        print(scale, seed, len(result['records']), round(time.monotonic()-start,1), flush=True)
