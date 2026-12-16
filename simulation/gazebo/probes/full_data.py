"""E17: make one shared read-only local motion and centre bank per complete drive.

No reference input. The original, untuned E15 sensor model is used on all six
drives. A separately supplied, complete Kimera-VIO track may be used instead.
No mixing estimators within a cohort or bridging a sensor interruption silently.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from kimera_motion import poses
from kimera_trial import images
from mv_roman_graph import packet
from mv_roman_landmarks import clusters
from paired_prepare import CAMERA_FLU, ORDER, centres, dumps
from roman_adapter import T_BODY_DEPTH, T_DEPTH_COLOR, local_origin


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, data):
    with path.open('x') as stream:
        stream.write(dumps(data)+'\n')


def covered_times(stamps, odom, imu):
    """Clip only unsupported leading or trailing frames, not difficult interiors."""
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError('Non-advancing image clock')
    lo, hi = max(np.min(x[:, 0]) for x in (odom, imu)), min(np.max(x[:, 0]) for x in (odom, imu))
    start, stop = int(np.searchsorted(stamps, lo)), int(np.searchsorted(stamps, hi, side='right'))
    if stop - start < 2:
        raise ValueError('No common motion interval')
    return start, stop


def motion(root, name, vio=None):
    raw = root/name
    manifest = json.loads((raw/'manifest.json').read_bytes())
    if manifest['owner'] != name or manifest['hz'] != 6:
        raise ValueError('Use the complete 6 Hz sensor archive for this drive')
    stamps, odom, imu = [], [], []
    for row in manifest['blocks']:
        file = raw / row['file']
        if file_hash(file) != row['sha256']:
            raise ValueError('Changed block: ' + str(file))
        with np.load(file, allow_pickle=False) as d:
            if d['owner'].item() != name:
                raise ValueError('Wrong sensor owner')
            stamps.extend(d['stamps'])
            odom.append(d['odom'])
            imu.append(d['imu'])
    if len(stamps) != manifest['samples'] or np.any(np.diff(stamps) <= 0):
        raise ValueError('Incomplete or unordered archive')
    if vio is None:
        odo, acc = np.vstack(odom), np.vstack(imu)
        start, stop = covered_times(stamps, odo, acc)
        T, report = poses(stamps[start:stop], odo, acc)
    else:
        from roman_adapter import Trajectory, VIO_GAP_NS
        with np.load(vio/(name+'.npz'), allow_pickle=False) as d:
            if d['owner'].item() != name or d['topic'].item() != f'/{name}/kimera_vio_ros/odometry':
                raise ValueError('Not a named Kimera VIO trajectory')
            raw_poses = list(zip(d['t_ns'], d['xyz'], d['xyzw']))
        trajectory = Trajectory(raw_poses, VIO_GAP_NS)
        start, stop = (int(np.searchsorted(stamps, min(s[0] for s in raw_poses))),
                       int(np.searchsorted(stamps, max(s[0] for s in raw_poses), side='right')))
        Ta = [trajectory.at(t) for t in stamps[start:stop]]
        if not Ta or any(a is None for a in Ta):
            raise ValueError('Missing Kimera-VIO coverage')
        T = np.stack(Ta) @ T_BODY_DEPTH @ T_DEPTH_COLOR
        T = local_origin(T[0], .40) @ T
        report = dict(method='Kimera VIO', sha256=file_hash(vio/(name+'.npz')))
    report.update(leading=start, trailing=len(stamps)-stop, input_frames=len(stamps),
                  max_image_interval_s=float(np.diff(stamps).max()/1e9),
                  raw_manifest=file_hash(raw/'manifest.json'))
    return manifest, stamps[start:stop], T, report


def stream(root, name, manifest, stamps, trajectory):
    store = get_typestore(Stores.ROS1_NOETIC)
    idx = 0
    for row in manifest['blocks']:
        with np.load(root/name/row['file'], allow_pickle=False) as d:
            for j, t in enumerate(d['stamps']):
                if t < stamps[0] or t > stamps[-1]:
                    continue
                if t != stamps[idx]:
                    raise ValueError('Frame and motion stamps differ')
                rgb, z, K = images(store, d, j)
                yield dict(id=f'{name}_{idx:05d}', robot_id=name, stamp_ns=int(t-stamps[0])+1,
                           rgb=rgb, depth=z, K=K, T_local_camera=trajectory[idx])
                idx += 1
    if idx != len(stamps):
        raise ValueError('Missing centre data')


class TrackInputs:
    """Lazy frames: E13 needs only poses after the detection pass."""
    def __init__(self, source, poses):
        self.source = source
        self.poses = poses

    def __iter__(self):
        return iter(self.source)

    def __getitem__(self, idx):
        return dict(T_local_camera=self.poses[idx])


def run(root, name, out, vio=None):
    cv2.setNumThreads(1)
    manifest, stamps, trajectory, report = motion(root, name, vio)
    body = trajectory @ CAMERA_FLU
    selected = set(centres(stamps, body))
    dest = out / name
    dest.mkdir(parents=True)
    items = []
    digest = sha256()

    def survey():
        for i, f in enumerate(stream(root, name, manifest, stamps, trajectory)):
            for v in (np.int64(stamps[i]), f['rgb'], f['depth'], f['K'], trajectory[i]):
                digest.update(v.tobytes())
            if i in selected:
                file = dest/(f['id']+'.npz')
                with file.open('xb') as archive:
                    np.savez_compressed(archive, rgb=f['rgb'], depth=f['depth'])
                items.append(dict(key=f['id'], index=i, t=int(stamps[i]), K=f['K'],
                                  body=body[i], camera=trajectory[i], sha256=file_hash(file)))
            yield f

    tracks = clusters(TrackInputs(survey(), trajectory))
    payload = packet(dict(objects=tracks, anchors={}))
    with (dest/'tracks.bin').open('xb') as archive:
        archive.write(payload)
    with (dest/'motion.npz').open('xb') as archive:
        np.savez_compressed(archive, t_ns=stamps, T_local_camera=trajectory)
    write(dest/'index.json', dict(name=name, samples=len(stamps), sha256=digest.hexdigest(),
          local='VIO' if vio else 'wheel+IMU', stamps=np.array(stamps), diagnostic=report,
          motion_hash=file_hash(dest/'motion.npz'), track_hash=sha256(payload).hexdigest(),
          path_m=float(np.linalg.norm(np.diff(body[:, :3, 3], axis=0), axis=1).sum()),
          centres=items))
    print(name, len(stamps), 'exposures', len(items), 'centres', len(tracks), 'uprights')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('name', choices=ORDER)
    cli.add_argument('out', type=Path)
    cli.add_argument('--vio', type=Path)
    run(**vars(cli.parse_args()))
