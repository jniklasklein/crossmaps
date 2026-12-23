"""Cold paired control / frozen contrast-witness experiment on one entire clip.

Run replay_preassignment_dense.py record first. This command consumes its frozen
real model outputs. No weights, sampling, recognition thresholds or backend
admission rules are changed. All captures (including pose rejections) go to
the production backend. The independent Gazebo judges only run after prediction.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from preassign_shared import clip_order, run
from replay_contrast_witness import generate
from score_preassignment_dense import local


def array_equal(left, right):
    """Byte equality, including dtypes/shapes; npz compression is not the input."""
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            return False
        for key in a.files:
            x, y = a[key], b[key]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                return False
    return True


def inventory(clip, stock, other, record):
    manifest = json.loads((clip/'manifest.json').read_bytes())
    order = clip_order(manifest)
    if [(t, r) for t, r, _ in order] != [
            (f['stamp_ns'], f['robot']) for f in record['frames']]:
        raise ValueError('native extraction does not cover the complete input schedule')
    gaps = {}
    for r, rows in manifest['robots'].items():
        dt = np.diff(np.array([f['stamp_ns'] for f in rows], dtype=np.int64))
        if np.any(dt <= 0):
            raise ValueError('out-of-order sensor captures')
        gaps[r] = dict(captures=len(rows), adjacent_intervals=len(dt),
                       within_witness_horizon=int((dt <= 2_500_000_000).sum()),
                       median_s=float(np.median(dt)*1e-9) if len(dt) else None)
    changes = Counter()
    reasons = Counter()
    previous = {}
    eligibility = {r:dict(integrated_captures=0, consecutive_integrated_within_horizon=0,
                           consecutive_with_pose_and_calibration_continuity=0,
                           consecutive_with_distinct_view=0) for r in gaps}
    for frame, (stamp, r, rel) in zip(record['frames'], order):
        source, target = stock/'control/shared_inputs'/rel, other/'shared_inputs'/rel
        if not array_equal(source, target):
            changes['different_backend_inputs'] += 1
        with np.load(source, allow_pickle=False) as d:
            meta = json.loads(d['metadata'].item())
            pose = d['T_local_camera'] if meta['integration_allowed'] else None
        reasons[str(meta['pose_quality']['status'])] += 1
        if (meta['stamp_ns'], meta['robot_id'], meta['integration_allowed']) != (
                stamp, r, frame['control']['accepted']):
            raise ValueError('source context / pose evidence mismatch')
        # This is an adjacent-capture eligibility diagnostic, not detection
        # recall: witnesses can also refer to an older anchor in the same track.
        if pose is None:
            previous.pop(r, None)
        else:
            stats = eligibility[r]
            stats['integrated_captures'] += 1
            if r in previous:
                pt, old, calib = previous[r]
                if stamp - pt <= 2_500_000_000:
                    stats['consecutive_integrated_within_horizon'] += 1
                    dist = np.linalg.norm(old[:3,3] - pose[:3,3])
                    dot = old[:3,2] @ pose[:3,2]
                    if calib == meta['calibration_id'] and dist <= .65 and dot >= .65:
                        stats['consecutive_with_pose_and_calibration_continuity'] += 1
                        stats['consecutive_with_distinct_view'] += int(
                            dist >= .025 or dot < math.cos(math.radians(2.5)))
            previous[r] = (stamp, pose, meta['calibration_id'])
        rasters = [arm/'rasters'/rel for arm in (stock/'control', other)]
        if any(f.is_file() != bool(meta['integration_allowed']) for f in rasters):
            raise ValueError('ownership raster missing or stale')
        if meta['integration_allowed'] and not array_equal(*rasters):
            changes['different_local_rasters'] += 1
    return dict(captures=len(order), per_robot={r:{**gaps[r], **eligibility[r]} for r in gaps},
                pose_states=dict(reasons),
                different_backend_inputs=changes['different_backend_inputs'],
                different_local_rasters=changes['different_local_rasters'])


def save(path, data):
    # The receipt is also a completion signal for a second process. Publish
    # it fully formed, without replacing an earlier experiment's evidence.
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, indent=2, allow_nan=False)
            out.flush()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stream_stock(clip, stock, out, config):
    if out.exists() or '.runtime' in out.resolve().parts:
        raise ValueError('supply a fresh output in scratch')
    hashes = []
    def await_capture(robot, stamp, rel):
        # record mode opens the feature bank *after* completing the surface
        # capture, raster and proposals for this frame. We only read surfaces.
        until = time.monotonic() + 180
        while not (stock/'features'/rel).is_file():
            if time.monotonic() > until:
                raise TimeoutError(f'No completed native surface capture for {robot} {stamp}')
            time.sleep(.2)
        hashes.append(digest(stock/'control/shared_inputs'/rel))
    result = run(clip, stock/'control/shared_inputs', config, await_capture=await_capture)
    save(out, dict(result=result, prediction_npz_sha256=hashes))


def main(clip, stock, out, config, reuse_equal=True, early_stock=None):
    if out.exists() or '.runtime' in out.resolve().parts:
        raise ValueError('supply a new experiment scratch directory')
    record = json.loads((stock/'record.json').read_bytes())
    if hashlib.sha256(config.read_bytes()).hexdigest() != record['config_sha256']:
        raise ValueError('control and contrast must use exactly the same config')
    stats = generate(clip, stock, out, measure_paint=False)
    save(out/'generation.json', stats)
    equality = inventory(clip, stock, out, record)
    save(out/'input-parity.json', equality)
    print('prediction input audit', equality, flush=True)
    contrast_shared = None
    if early_stock is not None and not early_stock.exists():
        if equality['different_backend_inputs'] or not reuse_equal:
            print('stock backend still running; independently scoring contrast', flush=True)
            contrast_shared = run(clip, out/'shared_inputs', config)
        until = time.monotonic() + 1800
        while not early_stock.is_file():
            if time.monotonic() > until:
                raise TimeoutError('no completed exact-input stock backend receipt')
            time.sleep(.5)
    for name, arm in [('stock', stock/'control'), ('contrast', out)]:
        print('scoring', name, flush=True)
        if name == 'contrast' and reuse_equal and equality['different_backend_inputs'] == 0:
            # Avoid a costly second identical backend pass. In particular do
            # NOT present its duplicated latency as an independent measurement.
            shared = dict(stock_shared, exact_input_reuse=True)
        elif name == 'stock' and early_stock is not None:
            early = json.loads(early_stock.read_bytes())
            checksums = [digest(arm/'shared_inputs'/p) for _, _, p in
                         clip_order(json.loads((clip/'manifest.json').read_bytes()))]
            approved = early['result']
            if (approved['clip_manifest_sha256'] != record['manifest_sha256'] or
                approved['config_sha256'] != record['config_sha256'] or
                early['prediction_npz_sha256'] != checksums):
                raise ValueError('precomputed backend did not use the exact same inputs')
            shared = dict(approved, exact_input_reuse=False)
        elif name == 'contrast' and contrast_shared is not None:
            shared = dict(contrast_shared, exact_input_reuse=False)
        else:
            shared = dict(run(clip, arm/'shared_inputs', config), exact_input_reuse=False)
        if name == 'stock':
            stock_shared = shared
        save(out/f'{name}-shared.json', shared)
        if name == 'contrast' and reuse_equal and equality['different_local_rasters'] == 0:
            raster = dict(stock_raster, exact_input_reuse=True)
        else:
            raster = dict(local(clip, arm), exact_input_reuse=False)
        if name == 'stock':
            stock_raster = raster
        save(out/f'{name}-local.json', raster)
    return equality


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['clip', 'stock', 'out']:
        p.add_argument(name, type=Path)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--stream-stock', action='store_true',
                   help='run only the stock backend in parallel with record; out is a new json file')
    p.add_argument('--early-stock', type=Path, help='reuse a complete exact-input stock backend receipt')
    p.add_argument('--rerun-identical', action='store_true',
                   help='also score identical backend inputs and rasters independently')
    a = p.parse_args()
    if a.stream_stock:
        stream_stock(a.clip, a.stock, a.out, a.config)
    else:
        main(a.clip, a.stock, a.out, a.config, not a.rerun_identical, a.early_stock)
