"""E16. Freeze local RGB-D streams into submap centres before reading any labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from kimera_extract import STEP, block
from kimera_motion import poses
from kimera_trial import images
from mv_roman_graph import summarize, packet
from roman_adapter import T_BODY_DEPTH, T_DEPTH_COLOR, ROBOTS

# All complete blocks of the E15 prefixes, plus a separate fourth prefix.
LIMITS = dict(acl_jackal=290, acl_jackal2=230, hathor=260, thoth=180)
ORDER = ('acl_jackal', 'acl_jackal2', 'sparkal1', 'sparkal2', 'hathor', 'thoth')
FLU_RDF = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
# Remove the optical extrinsics for ROMAN's gravity-aligned centre convention.
CAMERA_FLU = np.linalg.inv(FLU_RDF @ T_BODY_DEPTH @ T_DEPTH_COLOR)


def dumps(data):
    return json.dumps(data, default=lambda x: x.tolist(), allow_nan=False, separators=(',', ':'))


def centres(times, trajectory):
    """First pose, then strictly over 10 m chord or 50 s from the last."""
    if len(times) != len(trajectory) or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError('Missing or unordered sensor trajectory')
    keep = [0]
    for i, t in enumerate(times):
        prev = keep[-1]
        if (np.linalg.norm(trajectory[i][:3, 3] - trajectory[prev][:3, 3]) > 10
                or t - times[prev] > 50_000_000_000):
            keep.append(i)
    return keep


def demo(root, name):
    paths = sorted((root / 'captures').glob(ROBOTS[name] + '_*.npz'))
    if len(paths) != 118:
        raise ValueError('Use the dense E12 ROMAN sample')
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            yield (int(d['source_stamp_ns']), cv2.cvtColor(d['rgb'], cv2.COLOR_RGB2BGR),
                   d['depth'], d['K'], d['T_local_camera'])


def prefix(root, name):
    paths = [block(root/name, sec) for sec in range(0, LIMITS[name], STEP)]
    odom, imu, times = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            if d['owner'].item() != name:
                raise ValueError('Wrong cached run')
            times.extend(d['stamps'])
            odom.append(d['odom'])
            imu.append(d['imu'])
    trajectory, _ = poses(times, np.vstack(odom), np.vstack(imu))
    it = iter(trajectory)
    store = get_typestore(Stores.ROS1_NOETIC)
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            for i, t in enumerate(d['stamps']):
                yield (int(t), *images(store, d, i), next(it))


def prepare(root, name, out):
    directory = out / name
    directory.mkdir(parents=True)
    cv2.setNumThreads(1)
    stream = demo if name in ROBOTS else prefix
    frames, times = [], []
    digest = sha256()
    for i, (t, rgb, depth, K, T) in enumerate(stream(root, name)):
        if rgb.shape != (480, 640, 3) or depth.shape != rgb.shape[:2]:
            raise ValueError('Unexpected camera profile')
        for v in (np.int64(t), rgb, depth, K, T):
            digest.update(v.tobytes())
        times.append(t)
        frames.append(dict(id=f'{name}_{i:05d}', robot_id=name, stamp_ns=t-times[0]+1,
                           rgb=rgb, depth=depth, K=K, T_local_camera=T))
    body = np.stack([f['T_local_camera'] @ CAMERA_FLU for f in frames])
    ids = centres(times, body)
    items = []
    for i in ids:
        frame = frames[i]
        items.append(dict(key=frame['id'], index=i, K=frame['K'], t=times[i],
                          camera=frame['T_local_camera'], body=body[i]))
        with (directory / (frame['id'] + '.npz')).open('xb') as f:
            np.savez_compressed(f, rgb=frame['rgb'], depth=frame['depth'])
    # The same E13 tracks feed both CrossMaps and external geometric solvers.
    payload = packet(summarize(frames))
    with (directory / 'tracks.bin').open('xb') as f:
        f.write(payload)
    report = dict(name=name, samples=len(times), sha256=digest.hexdigest(),
                  local='VIO' if name in ROBOTS else 'wheel+IMU', stamps=times,
                  path_m=float(np.linalg.norm(np.diff(body[:, :3, 3], axis=0), axis=1).sum()),
                  track_hash=sha256(payload).hexdigest(), centres=items)
    with (directory/'index.json').open('x') as out_file:
        out_file.write(dumps(report) + '\n')
    print(name, len(times), len(ids), len(payload))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('name', choices=ORDER)
    parser.add_argument('out', type=Path)
    prepare(**vars(parser.parse_args()))
