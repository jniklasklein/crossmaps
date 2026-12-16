"""E25 · sensor-time causal motion. No previous job products or labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation, Slerp

from full_data import file_hash
from kimera_motion import _gravity_rotation
from paired_prepare import CAMERA_FLU, ORDER
from roman_adapter import T_BODY_DEPTH, T_DEPTH_COLOR, local_origin


MAX_DELAY = 250_000_000


def save(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    stage = path.with_suffix('.partial')
    with stage.open('xb') as f:
        np.savez(f, **arrays)
    if path.exists():
        raise FileExistsError(path)
    stage.rename(path)


def sensors(folder, name):
    manifest = json.loads((folder/'manifest.json').read_bytes())
    if manifest['owner'] != name or manifest['hz'] != 6:
        raise ValueError('Different sensor stream')
    stamps, wheel, imu = [], [], []
    for row in manifest['blocks']:
        path = folder / row['file']
        if file_hash(path) != row['sha256']:
            raise ValueError('Different sensor block')
        with np.load(path, allow_pickle=False) as d:
            if d['owner'].item() != name:
                raise ValueError('Different sensor owner')
            stamps.extend(d['stamps'])
            wheel.append(d['odom'])
            imu.append(d['imu'])
    if len(stamps) != manifest['samples']:
        raise ValueError('Incomplete paired stream')
    return manifest, np.asarray(stamps, dtype=np.int64), np.vstack(wheel), np.vstack(imu)


def past_bias(t, gyro, accel, speed, turn):
    """Mean gyro of confirmed quiet runs, from the qualifying sample onwards only."""
    quiet = ((np.abs(speed) < .005) & (np.abs(turn) < .005) &
             (np.linalg.norm(gyro, axis=1) < .04) &
             (np.abs(np.linalg.norm(accel, axis=1) - 9.81) < .6))
    # Add the first second of evidence only when the full second has elapsed.
    starts = np.maximum.accumulate(np.where(quiet, -1, np.arange(len(t)))) + 1
    qualified = quiet & (t - t[np.minimum(starts, len(t)-1)] >= 1.)
    first = qualified & ~np.r_[False, qualified[:-1]]
    sums = np.vstack((np.zeros(3), np.cumsum(gyro, axis=0)))
    increments = gyro * qualified[:, None]
    count = qualified.astype(int)
    idx = np.flatnonzero(first)
    increments[idx] += sums[idx] - sums[starts[idx]]
    count[idx] += idx - starts[idx]
    return np.cumsum(increments, axis=0) / np.maximum(1, count.cumsum())[:, None]


def orientation(t, imu, speed, turn):
    gyro, accel = imu[:, 1:4], imu[:, 4:7]
    bias = past_bias(t, gyro, accel, speed, turn)
    steps = (.5*(gyro[1:]+gyro[:-1])-bias[:-1]) * np.diff(t)[:, None]
    raw = np.empty((len(t), 3, 3))
    raw[0] = np.eye(3)
    for i, rot in enumerate(Rotation.from_rotvec(steps).as_matrix()):
        raw[i+1] = raw[i] @ rot
    acc = np.einsum('nij,nj->ni', raw, accel)
    integral = cumulative_trapezoid(acc, t, axis=0, initial=0.)
    velocity = speed[:, None]*(raw @ T_BODY_DEPTH[:3, 2])
    left = np.searchsorted(t, t - 3.)
    # At startup the wheel velocity difference can be ill-conditioned.
    gravity = acc.copy()
    valid = (t-t[left]) >= .25
    j = left[valid]
    gravity[valid] = ((integral[valid]-integral[j]) - (velocity[valid]-velocity[j])) / (
        t[valid]-t[j])[:, None]
    level = _gravity_rotation(gravity[0])
    return _gravity_rotation(gravity @ level.T) @ level @ raw


def forward_motion(wheel):
    """Signed odometric increments. No global heading, lag fit or smoothed twist integration."""
    R = Rotation.from_quat(wheel[:, 4:8]).as_matrix()
    d = np.diff(wheel[:, 1:3], axis=0)
    return np.r_[0., np.sum(d * R[1:, :2, 0], axis=1).cumsum()]


def nominal(stamps, wheel, imu):
    if (len(stamps) < 1 or np.any(np.diff(stamps) <= 0) or
            not np.isfinite(wheel).all() or not np.isfinite(imu).all()):
        raise ValueError('Invalid sensor inputs')
    wheel = wheel[np.argsort(wheel[:, 0], kind='stable')]
    imu = imu[np.argsort(imu[:, 0], kind='stable')]
    for rows in (wheel, imu):
        dt = np.diff(rows[:, 0])
        if len(rows) < 2 or np.any(dt <= 0) or np.any(dt > MAX_DELAY):
            raise ValueError('Sensor discontinuity')
    # Right bracket in gyro, then wheel. No extrapolation on released captures.
    t0 = int(stamps[0])
    u = (wheel[:, 0] - t0)*1e-9
    t = (imu[:, 0] - t0)*1e-9
    s = (stamps - t0)*1e-9
    hi = np.searchsorted(t, s)
    hi_w = np.searchsorted(u, t[np.minimum(hi, len(t)-1)])
    keep = (s >= max(u[0], t[0])) & (hi < len(t)) & (hi_w < len(u))
    if not keep.any():
        raise ValueError('No covered image')
    stamps, s = stamps[keep], s[keep]
    # Wheel and IMU epochs are float64 ns. Reserve 256 ns for rounding.
    last = wheel[hi_w[keep], 0].astype(np.int64) + 256
    release = np.maximum(stamps, last)
    if np.any(release-stamps > MAX_DELAY):
        raise ValueError('Motion bracket missed deadline')
    speed = np.interp(t, u, wheel[:, 8])
    turn = np.interp(t, u, wheel[:, 9])
    R = orientation(t, imu, speed, turn)
    forward = (R @ T_BODY_DEPTH[:3, 2])[:, :2]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    distance = np.interp(t, u, forward_motion(wheel))
    increments = .5*(forward[1:]+forward[:-1])*np.diff(distance)[:, None]
    xy = np.vstack((np.zeros(2), increments.cumsum(axis=0)))
    body = np.tile(np.eye(4), (len(s), 1, 1))
    body[:, :3, :3] = Slerp(t, Rotation.from_matrix(R))(s).as_matrix()
    body[:, :2, 3] = np.column_stack([np.interp(s, t, x) for x in xy.T])
    cam = body @ T_BODY_DEPTH @ T_DEPTH_COLOR
    return dict(t_ns=stamps, release_ns=release, elapsed_ns=release-stamps[0],
                raw_camera=local_origin(cam[0], .40) @ cam)


def scene(folder, manifest, stamps, motion):
    """Extract fresh RootSIFT corners at causally selected nominal poses."""
    from types import SimpleNamespace
    from scene_witness import _extract, _sample
    blocks = manifest['blocks']
    lengths = []
    for row in blocks:
        if 'frames' in row:
            lengths.append(row['frames'])
        else:
            with np.load(folder/row['file'], allow_pickle=False) as data:
                lengths.append(len(data['stamps']))
    view = SimpleNamespace(poses=motion['raw_camera'], stamps=motion['t_ns'],
                           name=manifest['owner'], folder=folder, blocks=blocks,
                           edges=np.cumsum([0, *lengths]),
                           leading=int(np.searchsorted(stamps, motion['t_ns'][0])))
    xyz, desc, index = _extract(view)
    return dict(raw_xyz=xyz, desc=desc, index=index, ids=_sample(view.poses))


def incremental_scales(length, near, far):
    """Each vote takes effect strictly after its second exposure."""
    from graph_scale23 import estimate
    updates = {}
    for family, rows in enumerate((near, far)):
        for row in rows:
            i, j, s = row
            if not (0 <= i < j < length and .75 <= s <= 1.25):
                raise ValueError('Bad scale vote')
            updates.setdefault(j, []).append((family, row))
    values = np.ones(length)
    history = [[], []]
    ratio = 1.
    for j in range(length):
        values[j] = ratio
        if j in updates:
            for family, row in updates[j]:
                history[family].append(row)
            ratio = sum(estimate(v)['scale'] for v in history)/2
    return values


def apply_scale(raw_camera, scales):
    """Only alter body increments, including neither ray lengths nor optical offsets."""
    p = (raw_camera @ CAMERA_FLU)[:, :3, 3]
    change = np.zeros_like(p)
    change[1:] = np.cumsum(np.diff(p, axis=0)*(scales[1:, None]-1.), axis=0)
    out = raw_camera.copy()
    out[:, :3, 3] += change
    return out, change


def calibrated(motion, corners):
    from graph_bearing23 import ray_step
    from graph_scale23 import votes
    raw = motion['raw_camera']
    run = dict(xyz=(raw @ CAMERA_FLU)[:, :3, 3])
    cam = raw[:, :3, 3]
    def collect(near):
        def step(a, b, d, i, j):
            return ray_step(a, b, d, cam[i], cam[j], near=near)
        return votes(run, corners['raw_xyz'], corners['desc'], corners['index'], step=step)
    near, far = collect(True), collect(False)
    scales = incremental_scales(len(raw), near, far)
    moved, change = apply_scale(raw, scales)
    return (dict(motion, T_local_camera=moved, scales=scales),
            dict(corners, xyz=corners['raw_xyz']+change[corners['index']]), (len(near), len(far)))


def drive(args):
    job, n, resume = args
    cv2.setNumThreads(1)
    manifest, stamps, wheel, imu = sensors(job/'raw'/n, n)
    result = nominal(stamps, wheel, imu)
    if resume:
        with np.load(job/'nominal'/(n+'.npz'), allow_pickle=False) as data:
            if not all(np.array_equal(result[k], data[k]) for k in result):
                raise ValueError('Nominal motion changed')
    else:
        save(job/'nominal'/(n+'.npz'), **result)
    lag = (result['release_ns'] - result['t_ns'])*1e-6
    print(n, len(stamps), '→', len(lag), 'delay ms', np.percentile(lag, [50, 95, 100]), flush=True)
    points = scene(job/'raw'/n, manifest, stamps, result)
    moved, corrected, counts = calibrated(result, points)
    save(job/'corners'/(n+'.npz'), **corrected)
    save(job/'motion'/(n+'.npz'), **moved)
    print(n, counts, 'last scale', moved['scales'][-1], flush=True)

def audit(args):
    """Truncate each sensor stream; independently reconstruct a nontrivial prefix."""
    job, n = args
    cv2.setNumThreads(1)
    manifest, stamps, wheel, imu = sensors(job/'raw'/n, n)
    with np.load(job/'motion'/(n+'.npz'), allow_pickle=False) as data:
        full = {k: data[k] for k in data.files}
    end = len(full['t_ns'])//2
    cutoff = int(full['release_ns'][end-1])
    images = stamps[stamps <= cutoff]
    result = nominal(images, wheel[wheel[:, 0] <= cutoff], imu[imu[:, 0] <= cutoff])
    if len(result['t_ns']) != end:
        raise ValueError('Different number of supported captures')
    points = scene(job/'raw'/n, manifest, images, result)
    moved, corrected, counts = calibrated(result, points)
    for k, v in moved.items():
        if not np.array_equal(v, full[k][:end]):
            raise ValueError(f'{n}: {k} changed before prefix cutoff')
    with np.load(job/'corners'/(n+'.npz'), allow_pickle=False) as data:
        for k, v in corrected.items():
            idx = data['ids' if k == 'ids' else 'index']
            if not np.array_equal(v, data[k][idx < end]):
                raise ValueError(f'{n}: {k} features changed before prefix cutoff')
    lag = (full['release_ns'] - full['t_ns'])*1e-6
    adjusted = np.flatnonzero(full['scales'] != 1.)
    first = None if not len(adjusted) else int(adjusted[0])
    output = dict(prefix=end, prefix_ns=cutoff, prefix_votes=counts,
                  first_scaled=first, last_scale=float(full['scales'][-1]),
                  frames=len(lag), lag_ms=np.percentile(lag, [50, 95, 100]).tolist(),
                  motion=file_hash(job/'motion'/(n+'.npz')),
                  corners=file_hash(job/'corners'/(n+'.npz')))
    print('Verified', n, output, flush=True)
    return n, output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job', type=Path)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--resume-nominal', action='store_true')
    p.add_argument('--audit', action='store_true')
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.audit:
            print(json.dumps(dict(pool.map(audit, [(args.job, n) for n in ORDER]))))
        else:
            list(pool.map(drive, [(args.job, n, args.resume_nominal) for n in ORDER]))
