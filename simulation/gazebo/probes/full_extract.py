"""E17: extract full Kimera Outdoor RGB-D and motion, never reference poses.

Usage: python full_extract.py DIR/thoth.bag OUT/thoth --workers 2
The bag may still be downloading (append-only). Use a new directory or
--resume to audit and reuse previously sealed blocks. Only manifest.json
signals completion. The last 10 s block may be short.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np
from rosbags.typesys import Stores, get_typestore

from kimera_extract import INFO, NS, RIG, STEP, block
from kimera_stream import MAGIC, _block, _decoded, _fields, _uint
from roman_adapter import COLOR, DEPTH, stamp


# Public campus_outdoor_1014_compressed/10_14_NAME.bag: byte length,
# first colour sensor stamp (ns), chunk count. Do not mix in demo bags.
EXPECTED = {
    'acl_jackal': (13509019813, 1665772901410534859, 43804),
    'acl_jackal2': (8631758198, 1665774559895665646, 27157),
    'hathor': (9463691728, 1666028921296962023, 32502),
    'sparkal1': (11660287003, 1665777596877297878, 38948),
    'sparkal2': (12883237754, 1666030210993398666, 42199),
    'thoth': (6288479514, 1666028147890374184, 20570),
}
HZ = 6
NAMES = {'forward/' + COLOR: 'rgb', 'forward/' + DEPTH: 'z',
         'forward/imu': 'imu', 'jackal_velocity_controller/odom': 'odom',
         **{'forward/' + k: k for k in INFO}}


class GrowingBag:
    """Blocking exact reads. A temporary end of file is NOT end of drive."""
    def __init__(self, path, stream, size, stall):
        self.path, self.stream, self.size, self.stall = path, stream, size, stall
        self.digest = sha256()
        self.pos = self.available = 0
        self.check_size()

    def check_size(self):
        st = os.fstat(self.stream.fileno())
        if not os.path.samestat(st, self.path.stat()) or not self.available <= st.st_size <= self.size:
            raise ValueError('Bag was replaced, truncated, or too large')
        self.available = st.st_size

    def read(self, n):
        if self.pos + n > self.size:
            raise ValueError('Record extends beyond expected bag size')
        deadline = time.monotonic() + self.stall
        while self.pos + n > self.available:
            previous = self.available
            self.check_size()
            if self.available > previous:
                deadline = time.monotonic() + self.stall
            elif time.monotonic() >= deadline:
                raise TimeoutError(f'No new bytes at {self.available}/{self.size}')
            else:
                time.sleep(.1)
        buf = self.stream.read(n)
        if len(buf) != n:
            raise ValueError('Unexpected short read')
        self.pos += n
        self.digest.update(buf)
        return buf


def chunks(bag, expected):
    if bag.read(len(MAGIC)) != MAGIC:
        raise ValueError('Expected ROS1 v2')
    header = _fields(_block(bag))
    _block(bag)
    if (header['op'] != b'\x03' or _uint(header['chunk_count']) != expected
            or _uint(header['conn_count']) != 11):
        raise ValueError('Unexpected Campus recording')
    index = int.from_bytes(header['index_pos'], 'little')
    count = 0
    while bag.pos < index:
        h = _fields(_block(bag))
        raw = _block(bag)
        if h['op'] == b'\x05' and h['compression'] == b'bz2':
            count += 1
            yield raw, _uint(h['size'])
        elif h['op'] != b'\x04' or len(raw) != 12 * _uint(h['count']):
            raise ValueError('Unexpected chunk or index')
    if bag.pos != index or count != expected:
        raise ValueError('Incomplete chunk sequence')
    # Include the terminal connection table and every chunk header in the hash.
    for i in range(11 + count):
        op = _fields(_block(bag))['op']
        _block(bag)
        if op != (b'\x07' if i < 11 else b'\x06'):
            raise ValueError('Unexpected bag directory')
    bag.check_size()
    if bag.pos != bag.size:
        raise ValueError('Incomplete bag directory')


def records(bag, owner, workers):
    connections = {}
    prefix = f'/{owner}/'
    for buf in _decoded(chunks(bag, EXPECTED[owner][2]), workers):
        g = BytesIO(buf)
        while g.tell() < len(buf):
            h, raw = _fields(_block(g)), _block(g)
            conn = _uint(h['conn'])
            if h['op'] == b'\x07':
                topic = h['topic'].decode()
                if not topic.startswith(prefix):
                    raise ValueError('Wrong bag owner')
                package, msg = _fields(raw)['type'].decode().split('/')
                connections[conn] = NAMES.get(topic[len(prefix):]), f'{package}/msg/{msg}'
            elif h['op'] == b'\x02':
                key, ty = connections[conn]
                if key is not None:
                    yield key, ty, raw
            else:
                raise ValueError('Unknown chunk record')
    if len(connections) != 11 or not set(NAMES.values()) <= {k for k, _ in connections.values()}:
        raise ValueError('Missing sensor streams')


def motion(key, msg):
    if key == 'imu':
        g, a = msg.angular_velocity, msg.linear_acceleration
        return [g.x, g.y, g.z, a.x, a.y, a.z]
    p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
    return [p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.linear.x, v.angular.z]


class Window:
    def __init__(self):
        self.stamps = {k: set() for k in ('rgb', 'z', 'imu', 'odom')}
        self.pending = {}
        self.chosen = {}
        self.imu = []
        self.odom = []

    def frame(self, key, t, t0, raw):
        # Integer arithmetic avoids rounding 1/6 s to a fixed ns duration.
        idx = ((t - t0) * HZ) // NS
        if idx < 0:
            return
        if idx in self.chosen and self.chosen[idx][0] <= t:
            self.pending.pop(t, None)
            return
        pair = self.pending.setdefault(t, {})
        pair[key] = raw
        if len(pair) == 2:
            self.chosen[idx] = (t, self.pending.pop(t))

    def save(self, path, owner, t0, camera, resume=False):
        selected = [self.chosen[i] for i in sorted(self.chosen)]
        images = {f'{i}_{name}': np.frombuffer(pair[name], np.uint8)
                  for i, (_, pair) in enumerate(selected) for name in ('rgb', 'z')}
        arrays = dict(**images, t0=t0, owner=owner, hz=HZ,
                      stamps=np.array([t for t, _ in selected], dtype=np.int64),
                      camera=np.stack([camera[k].K for k in INFO]),
                      distortion=camera[INFO[0]].D,
                      imu=np.array(sorted(self.imu), float).reshape(-1, 7),
                      odom=np.array(sorted(self.odom), float).reshape(-1, 10))
        if resume and path.exists():
            # A partial run has neither a manifest nor raw gap statistics.
            # Audit the source once for those counts. Reuse an existing block
            # only if EVERY field matches, including the original image bytes.
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != arrays.keys() or any(
                        not np.array_equal(saved[k], v) for k, v in arrays.items()):
                    raise ValueError(f'Cannot resume: inconsistent block {path}')
        else:
            temp = path.with_suffix('.partial')
            with temp.open('xb') as f:
                np.savez_compressed(f, **arrays)
            if path.exists():
                raise FileExistsError(path)
            temp.rename(path)
        return dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                    frames=len(selected), imu=len(self.imu), odom=len(self.odom),
                    paired=len(self.stamps['rgb'] & self.stamps['z']))


def summary(stamps, duplicates):
    if not stamps:
        raise ValueError('Missing sensor observations')
    ordered = np.array(stamps, dtype=np.int64)
    gaps = np.diff(ordered)
    return dict(first_ns=stamps[0], last_ns=stamps[-1], count=len(stamps),
                duplicates=duplicates, max_gap_ns=int(gaps.max(initial=0)),
                gaps_over_250ms=[[stamps[i], stamps[i+1]] for i in np.flatnonzero(gaps > NS//4)])


def extract(messages, folder, owner, t0, resume=False):
    windows = defaultdict(Window)
    store = get_typestore(Stores.ROS1_NOETIC)
    camera, blocks, sampled = {}, [], []
    duplicates = defaultdict(int)
    clocks = {k: [] for k in ('rgb', 'z', 'imu', 'odom')}
    first_rgb = True
    cursor = 0

    def flush(start):
        if set(camera) != set(INFO):
            raise ValueError('Missing CameraInfo')
        w = windows[start]
        del windows[start]
        for k, seen in w.stamps.items():
            clocks[k].extend(sorted(seen))
        sampled.extend(sorted(w.chosen))
        info = w.save(block(folder, start), owner, t0, camera, resume)
        blocks.append(info)
        print(owner, start, info['frames'], info['odom'], info['imu'], flush=True)

    for key, ty, raw in messages:
        t = stamp(raw)
        if key == 'rgb' and first_rgb:
            if t != t0:
                raise ValueError('Unexpected first colour stamp')
            first_rgb = False
        if key in INFO:
            msg = store.deserialize_ros1(raw, ty)
            if (msg.header.frame_id != RIG + key.split('/')[0] + '_optical_frame'
                    or (msg.height, msg.width) != (480, 640)):
                raise ValueError('Uncalibrated sensor')
            ref = camera.setdefault(key, msg)
            if not np.allclose(msg.K, ref.K) or not np.allclose(msg.D, ref.D):
                raise ValueError('Calibration changed')
            continue
        if not -NS*10 < t-t0 < NS*3600:
            raise ValueError('Implausible source clock')
        # Retain leading wheel and inertial samples and any tail beyond RGB.
        start = max(0, (t - t0) // (STEP * NS)) * STEP
        if start < cursor:
            raise ValueError('Sensor arrived outside two-second reorder allowance')
        while t >= t0 + (cursor + STEP + 2) * NS:
            flush(cursor)
            cursor += STEP
        w = windows[start]
        if t in w.stamps[key]:
            duplicates[key] += 1
            continue
        w.stamps[key].add(t)
        if key in ('rgb', 'z'):
            w.frame(key, t, t0, raw)
        else:
            row = motion(key, store.deserialize_ros1(raw, ty))
            getattr(w, key).append([t, *row])

    while windows:
        flush(cursor)
        cursor += STEP
    if not sampled:
        raise ValueError('No synchronized frames')
    streams = {k: summary(v, duplicates[k]) for k, v in clocks.items()}
    paired = sum(b['paired'] for b in blocks)
    bins = (max(clocks['rgb'][-1], clocks['z'][-1]) - t0) * HZ // NS + 1
    return dict(owner=owner, t0=t0, hz=HZ, samples=len(sampled),
                files=[b['file'] for b in blocks], blocks=blocks, streams=streams,
                paired=paired, rgb_only=len(clocks['rgb']) - paired,
                depth_only=len(clocks['z']) - paired,
                bins=bins, missing_bins=sorted(set(range(bins)).difference(sampled)))


def run(path, folder, workers=2, stall=300., resume=False):
    owner = path.stem
    if path.suffix != '.bag' or owner not in EXPECTED or workers < 1 or stall < 0:
        raise ValueError('Check bag name, workers and timeout')
    size, t0, _ = EXPECTED[owner]
    with path.open('rb') as f:
        bag = GrowingBag(path, f, size, stall)
        folder.mkdir(parents=True, exist_ok=resume)
        if (folder / 'manifest.json').exists():
            raise FileExistsError('This recording is already sealed')
        if resume and any(p.is_symlink() or not p.is_file() or p.suffix != '.npz'
                          for p in folder.iterdir()):
            raise ValueError('Resume expects only sealed .npz blocks')
        report = extract(records(bag, owner, workers), folder, owner, t0, resume)
        if set(p.name for p in folder.iterdir()) != set(report['files']):
            raise ValueError('Unexpected files in cache')
        report.update(bag_bytes=bag.pos, bag_sha256=bag.digest.hexdigest())
    temp = folder / 'manifest.partial'
    with temp.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    temp.rename(folder / 'manifest.json')
    print(owner, 'complete', report['samples'], 'frames,', len(report['missing_bins']), 'empty bins')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--stall', type=float, default=300., help='seconds without incoming bytes')
    parser.add_argument('--resume', action='store_true', help='Verify every field before reusing existing blocks')
    run(**vars(parser.parse_args()))
