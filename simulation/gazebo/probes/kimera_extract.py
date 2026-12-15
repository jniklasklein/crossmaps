"""Adapt indexed prefixes of Campus Outdoor raw ROS1 bags without scoring data.

Use sensor headers exclusively. Bag time is only a seek hint. Cache four exact
RGB-D pairs per second (one per 250 ms bin, if available), unfiltered wheel
and IMU observations and the matching CameraInfo. No map or ground truth.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from kimera_stream import records
from roman_adapter import COLOR, DEPTH, T_DEPTH_COLOR, metres, register, stamp

NS = 10**9
BIN = NS // 4
RIG = 'acl_jackal2/forward_'
INFO = ['color/camera_info', 'depth/camera_info']
STEP = 10


def epoch(path):
    for topic, receipt, _, raw in records(path, workers=1):
        if topic.endswith('/' + COLOR):
            return stamp(raw), receipt
    raise ValueError('Missing initial color stamp')


def block(folder, sec):
    return folder / f'{sec:04d}.npz'


def timed(values):
    keys = sorted(values)
    if not keys:
        raise ValueError('Missing motion samples')
    return np.array([[k, *values[k]] for k in keys], dtype=float)


def collect(path, folder, stop, workers):
    if stop % STEP or stop <= 0:
        raise ValueError('Use a positive multiple of ten seconds')
    folder.mkdir(exist_ok=True, parents=True)
    start = next((s for s in range(0, stop, STEP) if not block(folder, s).exists()), stop)
    if start == stop:
        return
    t0, first = epoch(path)
    store = get_typestore(Stores.ROS1_NOETIC)
    payload = {}
    camera = {}
    motion = {}
    saved = set()
    buffer = 2 * NS
    for topic, receipt, ty, raw in records(path, first + start*NS - buffer,
                                            first + stop*NS + buffer, workers):
        if topic != '/' + path.stem + '/' + topic.split('/', 2)[-1]:
            raise ValueError('Unexpected owner')
        key = topic.split('/', 2)[2].removeprefix('forward/')
        if key not in [COLOR, DEPTH, *INFO, 'imu', 'jackal_velocity_controller/odom']:
            continue
        t = stamp(raw)
        sec = ((t - t0) // (STEP * NS)) * STEP
        if t0 + (start + STEP)*NS + NS//2 < t:
            if start not in motion or start not in payload:
                raise ValueError(f'No sensor data at {start}')
            odom, imu = motion.pop(start)
            chunks = payload.pop(start)
            chosen = {}
            for ts, data in sorted(chunks.items()):
                if len(data) == 2:
                    chosen.setdefault((ts-t0)//BIN, ts)
            if set(camera) != set(INFO) or not chosen:
                raise ValueError('Unavailable calibration or synchronized frames')
            saved.add(start)
            # Store the selected original messages for repeatable adaptation.
            arrays = {f'{i}_{name}': np.frombuffer(chunks[ts][channel], np.uint8)
                      for i, ts in enumerate(chosen.values())
                      for name, channel in [('rgb', COLOR), ('z', DEPTH)]}
            dest = block(folder, start)
            with dest.open('xb') as f:
                np.savez_compressed(f, **arrays, odom=timed(odom), imu=timed(imu),
                                    stamps=np.array(list(chosen.values())), t0=t0,
                                    camera=np.stack([m.K for m in map(camera.get, INFO)]),
                                    distortion=camera[INFO[0]].D, owner=path.stem)
            print(path.stem, start, len(chosen), len(odom), len(imu), flush=True)
            start += STEP
            if start == stop:
                break
        if sec in saved:
            raise ValueError('Sensor arrived outside reorder allowance')
        if not start <= sec < stop:
            continue
        if key in (COLOR, DEPTH):
            # Keep all candidates until the identical header time is found.
            payload.setdefault(sec, {}).setdefault(t, {})[key] = raw
            continue
        msg = store.deserialize_ros1(raw, ty)
        if key in INFO:
            if msg.header.frame_id != RIG + key.split('/')[0] + '_optical_frame':
                raise ValueError('Uncalibrated sensor')
            camera.setdefault(key, msg)
            if not np.allclose(msg.K, camera[key].K) or not np.allclose(msg.D, camera[key].D):
                raise ValueError('Calibration changed')
        elif key == 'imu':
            g, a = msg.angular_velocity, msg.linear_acceleration
            motion.setdefault(sec, ({}, {}))[1][t] = [g.x, g.y, g.z, a.x, a.y, a.z]
        else:
            p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
            motion.setdefault(sec, ({}, {}))[0][t] = [
                p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.linear.x, v.angular.z]
    if start != stop:
        raise EOFError(f'Complete sensor blocks through {start} s, requested {stop} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('stop', type=int)
    parser.add_argument('--workers', type=int, default=3)
    collect(**vars(parser.parse_args()))
