"""E25 · Chronological detections at every valid 6 Hz image, no clustering.

The detector operates in gravity-rotated coordinates. Centre the camera on
zero so that a changing wheel-scale correction cannot leak into a detection.
Add the per-exposure causal camera translation only at clustering time.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from full_data import file_hash
from kimera_trial import images
from mv_roman_landmarks import detect
from paired_prepare import ORDER


@lru_cache(maxsize=1)
def _store():
    cv2.setNumThreads(1)
    return get_typestore(Stores.ROS1_NOETIC)


@lru_cache(maxsize=2)
def nominal(job, name):
    with np.load(job/'nominal'/(name+'.npz'), allow_pickle=False) as data:
        t, camera = data['t_ns'], data['raw_camera']
    if (len(t) < 2 or not np.all(np.diff(t) > 0) or
            camera.shape != (len(t), 4, 4) or not np.isfinite(camera).all()):
        raise ValueError('Bad nominal motion')
    return t, camera


def block(task):
    job, name, spec = task
    stamps, poses = nominal(job, name)
    path = job/'raw'/name/spec['file']
    if file_hash(path) != spec['sha256']:
        raise ValueError('Different source block')
    rows, exposures = [], []
    with np.load(path, allow_pickle=False) as source:
        clock = source['stamps']
        if source['owner'].item() != name or len(clock) != spec['frames']:
            raise ValueError('Unexpected block')
        for j, t in enumerate(clock):
            if t < stamps[0] or t > stamps[-1]:
                continue
            i = np.searchsorted(stamps, t)
            if stamps[i] != t:
                raise ValueError('Missing source image')
            rgb, depth, K = images(_store(), source, j)
            pose = poses[i].copy()
            pose[:3, 3] = 0.
            frame = dict(rgb=rgb, depth=depth, K=K, T_local_camera=pose)
            for k, (xy, w, h, count, _) in enumerate(detect(frame)):
                rows.append([i, k, *xy, w, h, count])
            exposures.append(i)
    return exposures, rows


def extract(job, name, pool):
    stamps, _ = nominal(job, name)
    manifest = job/'raw'/name/'manifest.json'
    meta = json.loads(manifest.read_bytes())
    if meta['hz'] != 6 or meta['owner'] != name:
        raise ValueError('Wrong archive')
    start = time.monotonic()
    blocks = meta['blocks']
    exposures, rows = [], []
    for j, (frames, found) in enumerate(pool.map(block, [(job, name, b) for b in blocks]), 1):
        exposures.extend(frames)
        rows.extend(found)
        if j == len(blocks) or j % 30 == 0:
            print(name, j, '/', len(blocks), len(exposures), 'frames', len(rows),
                  'detections', round(time.monotonic()-start, 1), 's', flush=True)
    records = np.array(rows, dtype=np.float64).reshape(-1, 7)
    if exposures != list(range(len(stamps))) or not np.isfinite(records).all():
        raise ValueError('Incomplete detections')
    out = job/'detections'
    out.mkdir(exist_ok=True)
    with (out/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f, rows=records, t_ns=stamps, source=file_hash(manifest),
                            nominal=file_hash(job/'nominal'/(name+'.npz')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('--drives', nargs='+', choices=ORDER, default=ORDER)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for drive in args.drives:
            extract(args.job, drive, pool)
