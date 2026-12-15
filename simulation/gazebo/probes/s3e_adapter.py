"""Read the ROS2 S3E v1 bag without starting ROS or exposing other sensors.

Only whitelisted CDR payloads are read. Pair before decoding JPEGs; sensor header
times must equal the SQLite timestamps (as in the Playground 2 release).
"""
from contextlib import closing
from pathlib import Path
import sqlite3

import cv2
import numpy as np

ROBOTS = {'Alpha': 'rover_a', 'Bob': 'rover_b', 'Carol': 'rover_c'}
TYPES = {'left_camera/compressed': 'CompressedImage',
         'right_camera/compressed': 'CompressedImage', 'imu/data': 'Imu'}
SKEW_NS = 5_000_000


def pair_indices(left, right):
    """Match once, within 5 ms (well below a half-period). Reject ambiguous clocks."""
    for times in (left, right):
        if any(b-a <= 2*SKEW_NS for a, b in zip(times, times[1:])):
            raise ValueError('Non-monotone, duplicate or ambiguous image times')
    i = j = 0
    while i < len(left) and j < len(right):
        dt = left[i]-right[j]
        if abs(dt) <= SKEW_NS:
            yield i, j
            i += 1
            j += 1
        elif dt < 0:
            i += 1
        else:
            j += 1


def inventory(db, agent, limit=None):
    if agent not in ROBOTS:
        raise ValueError('Unknown S3E agent')
    rows = []
    for suffix, msg in TYPES.items():
        name = f'/{agent}/{suffix}'
        keys = db.execute('SELECT id FROM topics WHERE name=? AND type=? AND serialization_format=?',
                          (name, 'sensor_msgs/msg/'+msg, 'cdr')).fetchall()
        if len(keys) != 1:
            raise ValueError(f'Expected one {name} stream')
        items = db.execute('SELECT timestamp,id FROM messages NOT INDEXED WHERE topic_id=? LIMIT ?',
                           (keys[0][0], -1 if limit is None else limit * (10 if msg=='Imu' else 1))).fetchall()
        if not items:
            raise ValueError(f'Empty topic {name}')
        rows.append(sorted(items))
    return rows


def packets(db, streams):
    """Yield left ns, signed skew ns, raw BGR pair, and IMU rows (previous, left]."""
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage, Imu

    def read(row, kind):
        ts, key = row
        blob, = db.execute('SELECT data FROM messages WHERE id=?', (key,)).fetchone()
        message = deserialize_message(blob, kind)
        stamp = message.header.stamp
        if stamp.sec * 10**9 + stamp.nanosec != ts:
            raise ValueError(f'Unexpected bag/header clock mismatch at {key}')
        return message

    def decode(row):
        data = read(row, CompressedImage).data
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Invalid image {row}')
        return image

    left, right, inertial = streams
    cursor = 0
    for i, j in pair_indices([r[0] for r in left], [r[0] for r in right]):
        ts = left[i][0]
        samples = []
        while cursor < len(inertial) and inertial[cursor][0] <= ts:
            m = read(inertial[cursor], Imu)
            g, a = m.angular_velocity, m.linear_acceleration
            samples.append((inertial[cursor][0]*1e-9, g.x, g.y, g.z, a.x, a.y, a.z))
            cursor += 1
        yield ts, right[j][0]-ts, decode(left[i]), decode(right[j]), np.array(samples).reshape(-1, 7)


def connect(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro&immutable=1', uri=True))
