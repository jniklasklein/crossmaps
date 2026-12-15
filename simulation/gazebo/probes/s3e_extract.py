"""Generate terminal-compatible RGB-D packets and cold mapper features for S3Ev1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from s3e_adapter import ROBOTS, connect, inventory, packets
from s3e_motion import Motion
from s3e_stereo import Stereo


def ground_origin(depth, K, R):
    """Set the local Z datum from the first stereo view of a level track.

    The E5 voxel grid expects a ground-relative pose, not camera height zero.
    Apply one constant translation, never per-frame corrections to motion.
    """
    v, u = np.where((depth > .2) & (depth <= 8))
    low = v >= depth.shape[0]*2//3
    z = ((np.column_stack((u[low], v[low], np.ones(low.sum())))
          @ np.linalg.inv(K).T @ R[2]) * depth[v[low],u[low]])
    if len(z) < 1000:
        raise ValueError('Insufficient first-view track depth')
    height = -float(np.median(z))
    if not .2 < height < 2 or np.median(np.abs(z+height)) > .1:
        raise ValueError('Unreliable ground reference in first view')
    return height


def process(bag, calibration, out, agent, limit=None, level_track=False):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(20261215)
    robot = ROBOTS[agent]
    path = calibration/(agent.lower()+'.yaml')
    stereo = Stereo(path)
    motion = Motion(stereo.K, stereo.R_imu_cam)
    report = dict(agent=agent, robot_id=robot, calibration_sha256=sha256(path.read_bytes()).hexdigest(),
                  baseline_m=stereo.baseline_m, bf=stereo.bf, K=stereo.K.tolist(),
                  level_track=level_track, frames=[])
    with connect(bag) as db:
        streams = inventory(db, agent, limit)
        report['input_counts'] = [len(v) for v in streams]
        for i, (stamp, skew, left, right, imu) in enumerate(packets(db, streams)):
            image, depth, stats = stereo.compute(left, right)
            pose, epoch, odom = motion.step(stamp*1e-9, image, depth, imu)
            if i == 0:
                report['height_m'] = ground_origin(depth, stereo.K, stereo.R_imu_cam)
            pose[2,3] += report['height_m']
            # Keep raw travel for the audit. On a level course the camera
            # height is constant, not an integral of noisy vertical steps.
            row = dict(stamp_ns=stamp, skew_ns=skew, depth=stats, epoch=epoch, motion=odom,
                       position=pose[:3, 3].tolist())
            if level_track:
                pose[2,3] = report['height_m']
            if i % 100 == 0:
                row['rectification'] = stereo.epipolar_error(left, right)
            # Fixed bursts: 3 shots, 6 frames apart, every 80 pairs. No match/GT selection.
            if i % 80 in (0, 6, 12):
                row['capture'] = f'{robot}_{i:05d}'
                with (out/'captures'/(row['capture']+'.npz')).open('xb') as f:
                    np.savez_compressed(f, rgb=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                        depth=depth, K=stereo.K, T_local_camera=pose, epoch=epoch,
                                        robot=robot, index=stamp*4+list(ROBOTS).index(agent),
                                        stamp_ns=stamp, block=epoch)
            report['frames'].append(row)
            if i % 250 == 0:
                print(agent, i, 'pairs processed, track epoch', epoch, flush=True)
    if not report['frames']:
        raise ValueError(f'No paired cameras for {agent}')
    (out/(agent+'.json')).write_text(json.dumps(report, allow_nan=False))
    return len(report['frames'])


def adapt(bag, calibration, out, limit=None, level_track=False):
    out.mkdir()
    (out/'captures').mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(process, bag, calibration, out, name, limit, level_track) for name in ROBOTS]
        print(dict(zip(ROBOTS, [task.result() for task in tasks])))


def features(folder):
    # Reuse E5's cold mapper and feature packet codec; keep the real sensor timestamps.
    import annex_features
    import collab_config

    original = collab_config.load_config
    observation = annex_features.observation

    def profile(path):
        cfg = original(path)
        a, b = cfg['robots']
        cfg['robots'] = [dict((a,b)[j%2], id=name, domain_id=80+j)
                         for j, name in enumerate(ROBOTS.values())]
        cfg['perception']['parameters']['grid_size_m'] = 320.0
        return cfg

    def actual(path, robot, session, seq):
        obs = observation(path, robot, session, seq)
        with np.load(path, allow_pickle=False) as data:
            obs['stamp_ns'] = int(data['stamp_ns'])
        return obs

    def jobs(directory):
        queue = []
        for path in directory.glob('*.npz'):
            with np.load(path, allow_pickle=False) as data:
                queue.append((int(data['index']), str(data['robot']), int(data['epoch']), path))
        if not queue or len({r[0] for r in queue}) != len(queue):
            raise ValueError('Expected unique captures')
        return sorted(queue)

    with patch.object(annex_features, 'jobs', jobs), patch.object(annex_features, 'observation', actual), \
         patch.object(collab_config, 'load_config', profile):
        annex_features.run(folder/'captures', folder/'features')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    sensors = sub.add_parser('adapt')
    sensors.add_argument('bag', type=Path)
    sensors.add_argument('calibration', type=Path)
    sensors.add_argument('out', type=Path)
    sensors.add_argument('--limit', type=int, help='prefix only for integration tests')
    sensors.add_argument('--level-track', action='store_true',
                         help='Use constant camera height for a level ground vehicle course only')
    sub.add_parser('features').add_argument('folder', type=Path)
    args = vars(parser.parse_args())
    {'adapt': adapt, 'features': features}[args.pop('operation')](**args)
