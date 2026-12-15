"""E12: can more native views or a metric-feature shortlist help on ROMAN?

Screen blind on all sampled frames. Only the proposal order changes: count
mutual ORB matches where BOTH ends have the verifier's usable depth. This
is a high-bandwidth diagnostic, not a radio protocol. Pose verification is
the unmodified E10 verifier, with no reference input or seeds from screening.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

import s3e_replay as e9
from s3e_replay import ev


def features(frame):
    keys, descriptors = cv2.ORB_create(nfeatures=1600, fastThreshold=12).detectAndCompute(
        frame['rgb'], None)
    if descriptors is None:
        return np.empty((0,32), np.uint8)
    xy = np.asarray([k.pt for k in keys])
    _, usable = ev.geometry._backproject_pixels(xy, frame['depth'], frame['K'])
    return descriptors[usable]


def mutual(left, right):
    if min(len(left),len(right)) < 2:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def reliable(a,b):
        return {(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(a,b,k=2)
                if m.distance < .72*n.distance}

    return len(reliable(left,right) & {(b,a) for a,b in reliable(right,left)})


def shortlist(frames,descriptors,pool):
    """E10 top two *earlier* candidates, tie by earlier receipt."""
    if len({f['robot_id'] for f in frames})!=2:
        raise ValueError('Expected two robot streams')
    for q,f in enumerate(frames):
        targets = [i for i in range(q) if frames[i]['robot_id']!=f['robot_id']]
        counts = pool.map(lambda t:mutual(descriptors[q], descriptors[t]),targets)
        yield from [((q,t),n) for n,t in sorted(zip(counts,targets),key=lambda p:(-p[0],p[1]))[:2]]


def screen(folder, out, workers):
    if out.exists():
        raise FileExistsError(out)
    code = e9.policy()
    frames = e9.load(folder,features=False)
    with ev.worker_settings(len(frames)), ThreadPoolExecutor(workers) as pool:
        descriptors = list(pool.map(features,frames))
        pairs = dict(shortlist(frames,descriptors,pool))
        print(len(pairs),'pairs from',len(frames),'frames',flush=True)
        grid = e9.verify(frames,pairs,workers)
    diagnostics = e9.diagnostics(grid,pairs)
    print(diagnostics,flush=True)
    rows = []
    for (q,t),n in pairs.items():
        fit = grid[q,t]
        row = dict(pair=[frames[q]['id'],frames[t]['id']], mutual=n,
                   ok=fit['ok'],reason=fit['reason'])
        if fit['ok']:
            row['T_target_source'] = fit['T_target_source']
        rows.append(row)
    if e9.policy()!=code:
        raise ValueError('Changed frozen gates')
    report = dict(code=code, generator=ev.sha(Path(__file__)),
                  inputs={f['id']:f['input_sha256'] for f in frames},
                  counts=[len(d) for d in descriptors], diagnostics=diagnostics, pairs=rows)
    with out.open('x') as stream:
        json.dump(ev.plain(report),stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    screen(**vars(parser.parse_args()))
