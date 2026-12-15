"""Prepare a bounded stereo slice and freeze independent RTAB-Map observations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess

import cv2
import numpy as np


class Stereo:
    def __init__(self, path):
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        self.size = tuple(int(fs.getNode('LEFT.' + field).real()) for field in ('width', 'height'))
        # In the S3Ev1 YAML, RIGHT.R and RIGHT.P's last column encode
        # the inter-camera rotation and the metric translation in millimetres.
        # They are not per-camera rectification rotations or a rectified P2.
        intrinsics = [fs.getNode(f'{side}.K').mat() for side in ('LEFT', 'RIGHT')]
        distortions = [fs.getNode(f'{side}.D').mat() for side in ('LEFT', 'RIGHT')]
        rotation = fs.getNode('RIGHT.R').mat()
        translation = fs.getNode('RIGHT.P').mat()[:, 3].copy() * .001
        nominal = fs.getNode('Camera.bf').real() / fs.getNode('Camera.fx').real()
        if nominal <= 0 or not np.isclose(np.linalg.norm(translation), nominal, rtol=.05):
            raise ValueError(f'Inconsistent S3Ev1 stereo baseline in {path}')
        left, right, p0, p1, *_ = cv2.stereoRectify(
            intrinsics[0], distortions[0], intrinsics[1], distortions[1], self.size,
            rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        self.K = p0[:, :3].copy()
        self.bf = -p1[0, 3]
        if self.bf <= 0:
            raise ValueError(f'Expected horizontal left-to-right stereo in {path}')
        self.maps = [cv2.initUndistortRectifyMap(k, d, r, self.K, self.size, cv2.CV_32FC1)
                     for k, d, r in zip(intrinsics, distortions, (left, right))]
        fs.release()
        self.matcher = cv2.StereoSGBM_create(numDisparities=160, blockSize=5, P1=200, P2=800,
                                             uniquenessRatio=10, speckleWindowSize=80, speckleRange=2)

    def convert(self, images):
        rect = []
        for image, maps in zip(images, self.maps):
            if image is None or image.shape[1::-1] != self.size:
                raise ValueError('Decoded image dimensions differ from calibration')
            rect.append(cv2.remap(image, *maps, cv2.INTER_LINEAR))
        gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in rect]
        disparity = self.matcher.compute(*gray).astype(np.float32) / 16
        mm = np.divide(1000 * self.bf, disparity, where=disparity > 0, out=np.zeros_like(disparity))
        mm[mm > 65535] = 0
        return rect[0], gray[1], np.rint(mm).astype(np.uint16)


def decode_compressed(data):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage

    return deserialize_message(data, CompressedImage)


def extract(db, calibration, out, ids, offset, duration, slop, decode=decode_compressed):
    with sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True) as bag:
        topics = {name: (idx, typ) for idx, name, typ in bag.execute('SELECT id,name,type FROM topics')}
        start = bag.execute('SELECT MIN(timestamp) FROM messages').fetchone()[0] + round(offset * 1e9)
        end = start + round(duration * 1e9)
        robots = {}
        for robot, alias in ids.items():
            dest = out / alias
            dest.mkdir()
            path = calibration / (robot.lower() + '.yaml')
            stereo = Stereo(path)
            names = [f'/{robot}/{side}_camera/compressed' for side in ('left', 'right')]
            if any(topics.get(n, (0, ''))[1] != 'sensor_msgs/msg/CompressedImage' for n in names):
                raise ValueError(f'Missing compressed stereo topics: {names}')
            def stream(name):
                rows = bag.execute('SELECT data FROM messages WHERE topic_id=? AND timestamp>=? '
                                   'AND timestamp<? ORDER BY timestamp,id', (topics[name][0], start, end))
                last = -1
                for (data,) in rows:
                    msg = decode(data)
                    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                    if stamp <= last:
                        raise ValueError(f'Nonmonotonic acquisition stamps: {name}')
                    last = stamp
                    yield stamp, msg.data
            streams = [stream(n) for n in names]
            pair = [next(s, None) for s in streams]
            counts = Counter()
            with (dest / 'frames.tsv').open('w') as frames:
                while all(p is not None for p in pair):
                    stamps = [p[0] for p in pair]
                    if abs(stamps[0] - stamps[1]) > slop:
                        i = int(stamps[1] < stamps[0])
                        counts['unmatched_' + names[i]] += 1
                        pair[i] = next(streams[i], None)
                        continue
                    rgb, right, depth = stereo.convert([cv2.imdecode(np.frombuffer(p[1], np.uint8), 1) for p in pair])
                    stamp = stamps[0]
                    if np.count_nonzero(depth) >= 80:
                        for suffix, img in [('.png', rgb), ('-right.png', right), ('-depth.png', depth)]:
                            if not cv2.imwrite(str(dest / f'{stamp}{suffix}'), img):
                                raise OSError('Failed writing stereo cache')
                        k = stereo.K
                        print(stamp, k[0, 0], k[1, 1], k[0, 2], k[1, 2], stereo.bf / k[0, 0], file=frames)
                        counts['paired'] += 1
                    else:
                        counts['insufficient_depth'] += 1
                    pair = [next(s, None) for s in streams]
                for i, item in enumerate(pair):
                    if item is not None:
                        counts['unmatched_' + names[i]] += 1 + sum(1 for _ in streams[i])
            if not counts['paired']:
                raise ValueError(f'No valid stereo pairs for {robot}')
            robots[alias] = dict(source=robot, topics=names, counts=counts, K=stereo.K.tolist(),
                                 calibration_id=hashlib.sha256(path.read_bytes()).hexdigest())
    return robots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frontend', required=True, type=Path)
    parser.add_argument('--robots', nargs='+', choices=['Alpha', 'Bob', 'Carol'], default=['Alpha', 'Bob'])
    parser.add_argument('--offset', type=float, default=0)
    parser.add_argument('--duration', type=float, default=30)
    parser.add_argument('--stereo-slop-ms', type=float, default=5)
    args = parser.parse_args()
    if not (len(set(args.robots)) == len(args.robots) >= 2 and args.offset >= 0 and
            args.duration > 0 and args.stereo_slop_ms >= 0):
        parser.error('Invalid interval or robot selection')
    args.output.mkdir(parents=True, exist_ok=False)
    aliases = dict(zip(('Alpha', 'Bob', 'Carol'), ('rover_a', 'rover_b', 'rover_c')))
    robots = extract(args.bag, args.calibration, args.output, {r: aliases[r] for r in args.robots},
                     args.offset, args.duration, round(args.stereo_slop_ms * 1e6))
    rows = []
    for alias, meta in robots.items():
        dest = args.output / alias
        subprocess.run([args.frontend.resolve()], cwd=dest, check=True)
        for seq, line in enumerate((dest / 'poses.tsv').read_text().splitlines()):
            stamp, *matrix = line.split()
            pose = np.eye(4)
            pose[:3] = np.asarray(matrix, dtype=float).reshape(3, 4)
            rows.append(dict(robot_id=alias, session_id=args.bag.stem, seq=seq, stamp_ns=int(stamp),
                             rgb_stamp_ns=int(stamp), image=f'{alias}/{stamp}.png', depth=f'{alias}/{stamp}-depth.png',
                             depth_scale=.001, depth_registration='registered', K=meta['K'],
                             calibration_id=meta['calibration_id'], T_local_camera=pose.tolist()))
        meta['counts']['tracked'] = sum(r['robot_id'] == alias for r in rows)
    manifest = dict(schema='crossmaps_rgbd_slice_v1', pose_source='estimated_odometry',
                    local_frame='per_robot_rtabmap_map', bag=str(args.bag.resolve()), robots=robots,
                    offset_s=args.offset, duration_s=args.duration, stereo_slop_ms=args.stereo_slop_ms,
                    observations=rows)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
