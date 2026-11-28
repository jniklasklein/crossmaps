#!/usr/bin/env python3
"""Read-only what-if: run the installed RGB-D verifier on all retained pairs
around each completed rendezvous. No ROS, simulated poses, model inference,
coordinator restore, map writes, or historical score changes.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

if __package__:
    from .score_separation import load_json, member, plain_file
else:
    from score_separation import load_json, member, plain_file
from collab_geometry import valid_transform, verify_rgbd


def plan(windows, frames, padding_s, pair_cap):
    if not math.isfinite(padding_s) or not 0 <= padding_s <= 30 or not 1 <= pair_cap <= 2048:
        raise ValueError("Expected padding 0–30 seconds and a total pair budget of 1–2048")
    if not windows or any(w.get('status') != 'closed' or not isinstance(w.get('end_ns'), int)
                          or not isinstance(w.get('start_ns'), int) or not 0 <= w['start_ns'] <= w['end_ns']
                          for w in windows):
        raise ValueError("Expected closed, timestamped trial windows")
    terminal = max(w['end_ns'] for w in windows)
    padding = round(padding_s * 1e9)
    jobs, total = [], 0
    for w in windows:
        if w['kind'] != 'rendezvous':
            continue
        lo, hi = max(0, w['start_ns']-padding), min(terminal, w['end_ns']+padding)
        sides = {r: sorted(i for i, f in frames.items() if f['robot_id']==r and lo<=f['stamp_ns']<=hi)
                 for r in ('rover_a', 'rover_b')}
        pairs = [(a,b) for a,b in product(*sides.values())
                 if frames[a]['feature_space_id']==frames[b]['feature_space_id']]
        total += len(pairs)
        if total > pair_cap:
            raise ValueError("Refusing partial sweep: total pairs exceed --pair-cap")
        jobs.append((dict(id=w['id'], low_ns=lo, high_ns=hi,
                          retained={r: len(ids) for r, ids in sides.items()}), pairs))
    if not jobs:
        raise ValueError("No rendezvous in this trial")
    return jobs


def sweep(evidence, *, padding_s=8., pair_cap=512, matcher_mode='auto'):
    evidence = Path(evidence)
    score = load_json(evidence/'evaluation.json', 1024**2)
    bench = score.get('benchmark', {})
    if not (score.get('terminal_sample') is True and bench.get('status')=='completed' and
            score.get('run_id') and score['run_id']==bench.get('run_id')):
        raise ValueError("A frozen completed benchmark scorecard is required")
    state = load_json(evidence/'state.json', 32*1024**2)
    if (state.get('schema')!='crossmaps_collaborative_store_v1' or set(state['robots'])!={'rover_a','rover_b'}
            or len(state['sessions'])!=2 or set(state['sessions'])!=set(state['robots'].values())):
        raise ValueError("Expected one retained session per rover")
    frames = {}
    for robot, sid in state['robots'].items():
        ids = state['sessions'][sid]['keyframe_ids']
        if len(ids) > 512:
            raise ValueError("Frame index exceeds backend limit")
        for key in ids:
            if not isinstance(key, str) or not re.fullmatch('[a-f0-9]{20}', key) or key in frames:
                raise ValueError("Invalid/duplicate indexed frame")
            p = evidence/f'frame-{key}.npz'
            plain_file(p, 32*1024**2)
            with zipfile.ZipFile(p) as z:
                meta=member(z, 'metadata', metadata=True)
            if (meta['id'], meta['robot_id'], meta['source_id'])!=(key, robot, sid) or not meta.get('feature_space_id'):
                raise ValueError("Frame identity mismatch")
            frames[key] = meta

    @lru_cache(maxsize=12)
    def load(key):
        p = evidence/f'frame-{key}.npz'
        with zipfile.ZipFile(p) as archive:
            for name in ('rgb', 'depth', 'K', 'T_local_camera'):
                size=archive.getinfo(name+'.npy').file_size
                if not 0 < size <= (16*1024**2 if name in ('rgb','depth') else 1024):
                    raise ValueError("Unreasonable pixel/calibration payload")
        with np.load(p, allow_pickle=False) as z:
            f=dict(frames[key], **{k:z[k] for k in ('rgb','depth','K','T_local_camera')})
        if (f['rgb'].ndim!=3 or f['rgb'].shape[2]!=3 or f['rgb'].dtype!=np.uint8 or
                f['depth'].shape!=f['rgb'].shape[:2] or f['depth'].dtype!=np.float32
                or f['K'].shape!=(3,3) or not np.isfinite(f['K']).all()):
            raise ValueError("Invalid RGB-D capture")
        valid_transform(f['T_local_camera'])
        return f

    jobs = plan(bench['windows'], frames, padding_s, pair_cap)
    checked = {tuple(sorted(p)) for p in state['verification_schedule']['checked']}
    cfg = state['config']
    params = dict(min_inliers=cfg['min_visual_inliers'], min_overlap=cfg['min_overlap'],
                  max_rmse=cfg['max_registration_rmse'], matcher_mode=matcher_mode)
    windows = []
    for window, pairs in jobs:
        reasons, winners = Counter(), []
        seen=0
        for a,b in pairs:
            left,right=load(a),load(b)
            was=tuple(sorted((a,b))) in checked
            seen+=was
            verdict=verify_rgbd(left, right, **params)
            reasons[verdict['reason']]+=1
            if verdict['ok']:
                relation=right['T_local_camera']@verdict['T_target_source']@np.linalg.inv(left['T_local_camera'])
                winners.append(dict(rover_a_frame=a,rover_b_frame=b,rover_a_stamp_ns=left['stamp_ns'],
                                    rover_b_stamp_ns=right['stamp_ns'],in_saved_check_history=was,
                                    inliers=int(verdict['inliers']),rmse_m=float(verdict['rmse']),
                                    T_rover_b_local_from_rover_a_local=relation.tolist()))
        windows.append(dict(window, pairs=len(pairs),in_saved_check_history=seen,
                            reasons=dict(sorted(reasons.items())),verified=winners))
    return dict(schema=1,run_id=score['run_id'],scenario=bench['scenario_id'],padding_s=padding_s,
                verifier_settings=params,windows=windows,scope="Same-window retained A/B pairs, including padding but never after route completion. "
                "Uses the current unseeded verifier; historic check membership is from the saved checkpoint, possibly after parking. "
                "Verified is not simulator-truth correctness or independent corroboration.")


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('evidence',type=Path,help="Path to the recording's evidence directory (active or archived)")
    ap.add_argument('--padding-s',type=float,default=8.)
    ap.add_argument('--pair-cap',type=int,default=512)
    ap.add_argument('--matcher-mode',choices=('auto','orb','perspective'),default='auto',
                    help='auto reproduces the original verifier; perspective opts into the extra family')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(sweep(args.evidence,padding_s=args.padding_s,pair_cap=args.pair_cap,
                           matcher_mode=args.matcher_mode),indent=2,allow_nan=False))
