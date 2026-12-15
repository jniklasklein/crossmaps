"""Cold RGB-D replay of MAGiC-SLAM's AriaMultiagent release.

Download with: hf download --repo-type dataset voviktyl/AriaMultiagent \\
    --revision 1ac9737aea45825373495dd6a4c42a8cd1f6af12 --local-dir data/AriaMultiagent
Run: python aria_adapter.py data/AriaMultiagent/room0 /tmp/room0

The authors' scripts/prepare_aria_room_data.py and
configs/AriaMultiagent/aria_multiagent.yaml (VladimirYugay/MAGiC-SLAM)
specify the already-rotated pinhole images, synthetic ADT optical depth
(10 m = 65535) and flattened row-major T_scene_camera matrices. These are
independent clips, not synchronized cameras. The synthetic 30 Hz clock
interleaves them deterministically; poses never enter odometry or sampling.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from s3e_motion import Motion


REVISION = '1ac9737aea45825373495dd6a4c42a8cd1f6af12'
ROOM_HASHES = {
    'room0': 'ba401e4804de999f2fdbe71477f171e9ce5e90e952ad315f67981b83b5e8c950',
    'room1': '15077d63f7cb7af9af96b858e6f2c97bab3a9007a0a77d0950ff919447e00422',
}
ROBOTS = ('rover_a', 'rover_b', 'rover_c')
K = np.array([[280., 0., 255.5], [0., 280., 255.5], [0., 0., 1.]])
R_LEVEL_CAMERA = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
HEIGHT_M = 1.4
FRAMES = 500
STRIDE = 25
SCALE = 6553.5


def release_info(room):
    """Hash only the six input streams and three reference files in canonical order."""
    if room.name not in ROOM_HASHES:
        raise ValueError('Expected room0 or room1 from the AriaMultiagent release')
    digest, size = sha256(), 0
    for j in range(len(ROBOTS)):
        names = [f'results/{kind}{i:06d}.{ext}'
                 for i in range(FRAMES) for kind, ext in (('frame', 'jpg'), ('depth', 'png'))]
        for name in names + ['traj.txt']:
            data = (room / f'agent_{j}' / name).read_bytes()
            digest.update(sha256(data).digest())
            size += len(data)
    if digest.hexdigest() != ROOM_HASHES[room.name]:
        raise ValueError(f'Unexpected {room.name} release contents: {digest.hexdigest()}')
    return dict(repository='voviktyl/AriaMultiagent', revision=REVISION,
                room=room.name, bytes=size, files=3*(2*FRAMES+1), sha256_of_hashes=digest.hexdigest())


def read_pair(directory, i):
    image = cv2.imread(str(directory / f'frame{i:06d}.jpg'), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(directory / f'depth{i:06d}.png'), cv2.IMREAD_UNCHANGED)
    if (image is None or depth is None or image.shape != (512, 512, 3)
            or depth.shape != image.shape[:2] or depth.dtype != np.uint16):
        raise ValueError(f'Invalid Aria RGB-D frame {i}')
    return image, depth.astype(np.float32) / SCALE


def process(directory, captures, j):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(20261215)
    robot = ROBOTS[j]
    motion = Motion(K, R_LEVEL_CAMERA)
    resets, inliers, errors, valid = [], [], [], []
    for i in range(FRAMES):
        stamp = 1_000_000_000 + round(i * 1e9 / 30)
        bgr, depth = read_pair(directory, i)
        valid.append(np.count_nonzero(depth) / depth.size)
        pose, epoch, diag = motion.step(stamp * 1e-9, bgr, depth, [])
        if diag['status'] == 'reset':
            resets.append(dict(frame=i, reason=diag['reason']))
        elif diag['status'] == 'tracked':
            inliers.append(diag['inliers'])
            errors.append(diag['median_px'])
        if i % STRIDE == 0:
            pose[2, 3] += HEIGHT_M  # arbitrary datum, not a per-frame height constraint
            with (captures / f'{robot}_{i:05d}.npz').open('xb') as f:
                np.savez_compressed(f, rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                    depth=depth, K=K, T_local_camera=pose, epoch=epoch,
                                    robot=robot, index=stamp*4+j, stamp_ns=stamp, block=epoch)
    return dict(robot=robot, frames=FRAMES, captures=len(range(0, FRAMES, STRIDE)),
                tracked=len(inliers), resets=resets, mean_valid_depth=float(np.mean(valid)),
                median_inliers=float(np.median(inliers)) if inliers else None,
                median_residual_px=float(np.median(errors)) if errors else None)


def load_reference(path):
    values = np.loadtxt(path, ndmin=2)
    if values.shape != (FRAMES, 16) or not np.isfinite(values).all():
        raise ValueError('Expected one finite 4x4 transform per Aria exposure')
    poses = values.reshape(-1, 4, 4)
    R = poses[:, :3, :3]
    if not (np.allclose(poses[:, 3], [0, 0, 0, 1]) and
            np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-6) and
            np.allclose(np.linalg.det(R), 1.)):
        raise ValueError('Invalid Aria reference pose')
    return poses


def adapt(room, out):
    info = release_info(room)
    out.mkdir()
    captures = out / 'captures'
    captures.mkdir()
    source = [room / f'agent_{j}' for j in range(len(ROBOTS))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(process, path / 'results', captures, j)
                for j, path in enumerate(source)]
        agents = [job.result() for job in jobs]

    # Read poses only after all three motion workers exit.
    reference = {}
    for robot, directory in zip(ROBOTS, source):
        poses = load_reference(directory / 'traj.txt')
        for i in range(0, FRAMES, STRIDE):
            reference[f'{robot}_{i:05d}'] = poses[i].tolist()
    labels = out / 'reference.json'
    labels.write_text(json.dumps(reference, sort_keys=True, allow_nan=False))
    report = dict(download=info, K=K.tolist(), depth_units_per_m=SCALE,
                  depth_source='ADT ground-truth optical Z; not measured depth',
                  pose_source='independent RGB-D optical flow + PnP, no IMU',
                  local_origin_m=HEIGHT_M, replay_hz=30, synchronized=False, stride=STRIDE,
                  agents=agents, reference_sha256=sha256(labels.read_bytes()).hexdigest())
    (out / 'adapter.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(agents)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('room', type=Path)
    parser.add_argument('out', type=Path)
    adapt(**vars(parser.parse_args()))
