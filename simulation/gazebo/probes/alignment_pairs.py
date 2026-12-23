"""E0: exhaustive, truth-blind camera checks on an immutable simulator cutoff.

A cache is scratch data, never an estimator input. The replay harness may look
up only requested checks. All-pair labels are reserved for the offline judge.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'
sys.path.insert(0, str(APP))
import collab_geometry as geometry
import collab_visual_matches as features
from collab_backend import plain

MATCHER = ('collab_geometry.py', 'collab_visual_matches.py', 'collab_pnp.py')
SCORING = dict(max_translation_m=.10, max_rotation_deg=5., ray_stride=12,
               depth_tolerance_m=.15, min_directional_fraction=.25)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load_cutoff(run, evidence):
    path = run/'probe-estimator-cutoff.json'
    cut = read(path)
    if (cut['run_id'] != run.name or cut['kind'] != 'terminal_estimator_geometry'
            or cut.get('manually_edited') or not 1 < len(cut['frames']) <= 512):
        raise ValueError('Expected an unedited simulation cutoff')
    frames, hashes, sources = [], {}, {}
    for key, entry in sorted(cut['frames'].items()):
        if not re.fullmatch('[a-f0-9]{20}', key):
            raise ValueError('Invalid capture ID')
        payload = evidence / f'frame-{key}.npz'
        hashes[key] = sha(payload)
        with np.load(payload, allow_pickle=False) as data:
            f = json.loads(data['metadata'].item())
            if (f['id'] != key or entry[:3] != [f['source_id'], f['submap_id'], f['stamp_ns']]
                    or sources.setdefault(f['robot_id'], f['source_id']) != f['source_id']):
                raise ValueError('Wrong source, session or timestamp')
            for name in ('rgb', 'depth', 'K', 'T_local_camera', 'T_camera_base', 'points_camera',
                         'colors', 'global_descriptor', 'geometry_descriptor'):
                f[name] = data[name] if name in data and data[name].size else None
            if (f['depth'].shape != f['rgb'].shape[:2] or f['K'].shape != (3, 3)
                    or f['depth'].dtype != np.float32 or f['rgb'].dtype != np.uint8):
                raise ValueError('Bad RGB-D/calibration')
            for i, surface in enumerate(f['surfaces']):
                for field in ('dino', 'clip', 'points_camera', 'capture_dino'):
                    k = f's{i}_{field}'
                    array = data[k] if k in data else None
                    surface[field] = array if array is not None and array.size else None
        frames.append(f)
    if len(set(sources.values())) != 2 or len(sources) != 2 or len({f['feature_space_id'] for f in frames}) != 1:
        raise ValueError('Need two compatible sources')
    # The original coordinator receipt order is independent of route phase.
    frames.sort(key=lambda f:(f['received_monotonic'], f['robot_id'], f['id']))
    for f in frames:
        f['arrival_s'] = f['received_monotonic'] - frames[0]['received_monotonic']
    config = cut['config']
    recipe = dict(min_inliers=config['min_visual_inliers'], min_overlap=config['min_overlap'],
                  max_rmse=config['max_registration_rmse'], matcher_mode='auto')
    identity = dict(schema=1, run=run.name, inputs=hashes, cutoff=sha(path), matcher=recipe,
                    opencv=cv2.__version__, numpy=np.__version__, scoring=SCORING,
                    code={p:sha(APP/p) for p in MATCHER}, order=[f['id'] for f in frames])
    return frames, config, identity


def all_pairs(frames):
    for i, query in enumerate(frames):
        for target in frames[:i]:
            if query['robot_id'] != target['robot_id']:
                yield query, target


@contextmanager
def worker_settings(count):
    # Reuse immutable image descriptors across the grid. Do not change
    # descriptor resolution, detection thresholds, solver or verifier mode.
    old_limit, threads = features._CACHE_LIMIT, cv2.getNumThreads()
    features._CACHE_LIMIT = 3*count
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        features._CACHE_LIMIT = old_limit
        features._CACHE.clear()


def freeze(run, evidence, out, workers):
    frames, cfg, identity = load_cutoff(run, evidence)
    provenance = dict(identity=identity, config=cfg, generator=sha(Path(__file__)),
                      baseline={p.name:sha(p) for p in sorted(APP.glob('collab_*.py'))})
    pairs = list(all_pairs(frames))
    def measure(pair):
        a,b = pair
        result = geometry.verify_rgbd(a, b, **identity['matcher'])
        return dict(source=a['id'], target=b['id'], verification=plain(result))
    start = time.monotonic()
    with out.open('x') as file, worker_settings(len(frames)), ThreadPoolExecutor(workers) as pool:
        print(json.dumps(provenance, allow_nan=False), file=file, flush=True)
        for i, item in enumerate(pool.map(measure, pairs), 1):
            print(json.dumps(item, allow_nan=False, separators=(',',':')), file=file)
            if i%100==0 or i==len(pairs):
                file.flush()
                print(f"{run.name}: {i}/{len(pairs)} checks in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    freeze(**vars(args))
