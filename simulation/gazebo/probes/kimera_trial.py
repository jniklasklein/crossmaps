"""E15. Fixed-budget Campus Outdoor tests. No reference or hand-eye inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from dense_ground import blind, consensus, correlation, ev, graph, peak, tile
from kimera_extract import NS, RIG, STEP, block
from kimera_motion import poses
from roman_adapter import T_DEPTH_COLOR, metres, register, stamp

CAP = 22_528_921
N = 118
# Elapsed seconds from each bag's first colour sensor stamp, end exclusive.
CASES = {
    'apart': (('acl_jackal', 20, 60), ('thoth', 20, 60)),
    'crossing': (('acl_jackal', 150, 200), ('thoth', 130, 180)),
    'avenue': (('acl_jackal', 210, 250), ('hathor', 180, 220)),
    'avenue_next': (('acl_jackal', 250, 290), ('hathor', 220, 260)),
}


def images(store, data, i):
    rgb, z = [store.deserialize_ros1(data[f'{i}_{name}'], 'sensor_msgs/msg/' + kind)
              for name, kind in [('rgb', 'CompressedImage'), ('z', 'Image')]]
    if (rgb.header.frame_id != RIG + 'color_optical_frame'
            or z.header.frame_id != RIG + 'depth_optical_frame'
            or stamp(data[f'{i}_rgb']) != stamp(data[f'{i}_z'])
            or stamp(data[f'{i}_rgb']) != data['stamps'][i]):
        raise ValueError('Not a synchronized pair on the expected rig')
    K, Kd = data['camera'].reshape(2, 3, 3)
    image = cv2.imdecode(rgb.data, cv2.IMREAD_COLOR)
    if image.shape != (480, 640, 3) or (z.height, z.width) != image.shape[:2]:
        raise ValueError('Different camera profile')
    maps = cv2.initUndistortRectifyMap(K, data['distortion'], None, K, (640, 480), cv2.CV_32FC1)
    image = cv2.remap(image, *maps, cv2.INTER_LINEAR)
    depth = register(metres(z), Kd, T_DEPTH_COLOR, K, image.shape[:2])
    return image, depth, K


def load(root, spec, robot):
    owner, begin, end = spec
    folder = root / owner
    odom, imu, keys = [], [], []
    for sec in range(0, end, STEP):
        with np.load(block(folder, sec)) as data:
            if data['owner'].item() != owner:
                raise ValueError('Wrong route')
            odom.append(data['odom'])
            imu.append(data['imu'])
            if sec >= begin:
                keys.extend((sec, i, int(t)) for i, t in enumerate(data['stamps']))
    if len(keys) < N:
        raise ValueError('Too few synchronized views')
    selected = [keys[i] for i in np.rint(np.linspace(0, len(keys)-1, N)).astype(int)]
    times = [k[2] for k in selected]
    wheel, inertial = np.vstack(odom), np.vstack(imu)
    T, diagnostics = poses(times, wheel, inertial)
    frames = []
    digest = sha256()
    for x in (wheel, inertial):
        digest.update(x.astype('<f8').tobytes())
    store = get_typestore(Stores.ROS1_NOETIC)
    for j, (sec, i, t) in enumerate(selected):
        with np.load(block(folder, sec)) as data:
            rgb, depth, K = images(store, data, i)
        for x in (np.int64(t), rgb, depth, K, T[j]):
            digest.update(x.tobytes())
        frames.append(dict(id=f'{robot}_{j:05d}', robot_id=robot, stamp_ns=t-times[0]+1,
                           rgb=rgb, depth=depth, K=K, T_local_camera=T[j]))
    return frames, dict(route=owner, bounds_s=[begin, end], sha256=digest.hexdigest(),
                        times=dict(zip([f['id'] for f in frames], times)), motion=diagnostics)


def send(image, pose):
    import zlib
    payload = zlib.compress(image.tobytes() + pose.astype('<f8').tobytes(), 1)
    raw = zlib.decompress(payload)
    return (np.frombuffer(raw, np.int8, count=image.size).reshape(image.shape),
            np.frombuffer(raw, '<f8', offset=image.size).reshape(4, 4), len(payload)+4)


def landmark(a, b, cap=CAP):
    # Rebuild the two E13 packets to log failed gates as well as successes.
    packets = [graph.packet(graph.summarize(s)) for s in (a, b)]
    used = sum(len(p)+4 for p in packets)
    if used > cap:
        return dict(bytes=0, rows=[], reason='budget')
    sides = [graph.decode(p) for p in packets]
    d = graph.proposal(*(s['objects'] for s in sides))
    out = dict(bytes=used, tracks=d['tracks'], rows=[], proposed=bool(d['accepted']))
    if 'best' in d:
        out.update(pairs=len(d['best']['pairs']), width=d['width'], rmse=d['rmse'],
                   score=d['best']['score'], rival=d['rival']['score'] if d['rival'] else 0)
    if not d['accepted']:
        return dict(out, reason='layout gate')
    for s, frames in zip(sides, (a, b)):
        if sum(graph.sidewalk(f) is not None for f in frames[:15]) < 5:
            return dict(out, reason='insufficient ground patches')
    if any('local' not in row for row in graph.estimates(d['best'], *sides)):
        return dict(out, reason='missing anchor plane')
    try:
        # Same E14 upright fit and sidecars. Do not apply any estimated tilt.
        model = blind(a+b, cap)
    except ValueError as exc:
        if str(exc) != 'Unexpected camera tilt':
            raise
        return dict(out, reason='tilt bound')
    out['bytes'] = model['bytes']
    bank = {}
    for j, frames in enumerate((a, b)):
        for key in sorted({r['ids'][j] for r in model['rows']}):
            image, P = tile(frames, key)
            if j == 0:
                image, P, size = send(image, P)
                if out['bytes'] + size > cap:
                    return dict(out, reason='budget')
                out['bytes'] += size
            bank[key] = image, P
    fields = []
    for row in model['rows']:
        (x, p), (y, q) = [bank[k] for k in row['ids']]
        fields.append(correlation(x, y, q @ row['upright'] @ np.linalg.inv(p)))
    out['shift'] = consensus(fields)
    for row, field in zip(model['rows'], fields):
        (_, p), (_, q) = [bank[k] for k in row['ids']]
        G = q @ row['upright'] @ np.linalg.inv(p)
        G[:2, 3] += out['shift']
        out['rows'].append(dict(ids=row['ids'], T=np.linalg.inv(q) @ G @ p,
                                texture=peak(field), seed=row['local']))
    return dict(out, reason='estimated')


def run(folder, name, arm, out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    (a, first), (b, second) = [load(folder, spec, robot)
                               for spec, robot in zip(CASES[name], ('rover_a', 'rover_b'))]
    if arm == 'direct':
        from kimera_direct import run as match
    else:
        match = landmark
    result = match(a, b, CAP)
    if not 0 <= result['bytes'] <= CAP:
        raise ValueError('Communication limit')
    report = dict(case=name, arm=arm, cap=CAP, inputs=[first, second], result=result)
    with out.open('x') as stream:
        json.dump(ev.plain(report), stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(name, arm, len(result['rows']), result['bytes'], result.get('reason'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('name', choices=CASES)
    parser.add_argument('arm', choices=['landmark', 'direct'])
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
