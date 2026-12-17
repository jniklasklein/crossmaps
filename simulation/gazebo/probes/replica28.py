"""MAGS-SLAM's ReplicaMultiAgent Plus four-agent Table 7 scenes.

See https://mags-slam.github.io/dataset/ for archives and pinhole convention.
Use agents() then read_pair() on the estimation side. Only reference() opens
the camera trajectories. Per-agent frame indexes provide the 30 Hz clock;
neither reference timestamps nor semantic labels are used for estimation.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np


# Scene name -> (total frames, shortest and longest stream, archive bytes).
_RELEASE = {
    'Office-2': (4325, 881, 1303, 1521244387),
    'Apart-0': (7792, 1696, 2238, 2742777579),
    'Apart-2': (9516, 2062, 3049, 3375316187),
}
SCENES = tuple(_RELEASE)
ROBOTS = ('rover_a', 'rover_b', 'rover_c', 'rover_d')
K = np.array([[320., 0., 320.], [0., 320., 240.], [0., 0., 1.]])
HEIGHT, WIDTH = 480, 640
HZ = 30


def _directory(scene, robot):
    if scene.name not in SCENES:
        raise ValueError(f'Expected a ReplicaMultiAgent Plus scene in {SCENES}')
    prefix = scene.name.lower().replace('-', '_')
    return scene / f'{prefix}_part{ROBOTS.index(robot)+1}'


def agents(scene: Path) -> dict[str, int]:
    """Validate blind inputs only, including every RGB/depth pairing."""
    counts = {}
    for robot in ROBOTS:
        root = _directory(scene, robot)
        calibration = np.loadtxt(root/'intrinsics.txt').ravel()
        # 90-degree FOV produces 320.00000000000006 in the release.
        if calibration.shape != (6,) or not np.allclose(
                calibration, [320, 320, 320, 240, WIDTH, HEIGHT], rtol=0., atol=1e-8):
            raise ValueError(f'{root}: unexpected calibration')
        colors = {p.name for p in (root/'rgb').glob('*.png')}
        depths = {p.name for p in (root/'depth').glob('*.png')}
        if not colors or colors != depths or colors != {f'{i:06d}.png' for i in range(len(colors))}:
            raise ValueError(f'{root}: incomplete or non-contiguous frame pairs')
        counts[robot] = len(colors)
    sizes = counts.values()
    if (sum(sizes), min(sizes), max(sizes)) != _RELEASE[scene.name][:3]:
        raise ValueError(f'{scene}: unexpected stream lengths {counts}')
    return counts


def read_pair(scene: Path, robot: str, i: int):
    """Return one native BGR image and metric optical depth; zero stays invalid."""
    root = _directory(scene, robot)
    name = f'{i:06d}.png'
    bgr = cv2.imread(str(root/'rgb'/name), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(root/'depth'/name), cv2.IMREAD_UNCHANGED)
    if (bgr is None or depth is None or bgr.shape != (HEIGHT, WIDTH, 3)
            or bgr.dtype != np.uint8 or depth.shape != (HEIGHT, WIDTH)
            or depth.dtype != np.uint16):
        raise ValueError(f'{root}: invalid RGB-D observation {name}')
    return bgr, depth.astype(np.float32) / 1000.


def reference(scene: Path) -> dict[str, np.ndarray]:
    """Judge only. TUM xyzw, world_from_OpenGL_camera -> world_from_OpenCV_camera."""
    result = {}
    for robot, count in agents(scene).items():
        path = _directory(scene, robot)/'groundtruth.txt'
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape != (count, 8) or not np.isfinite(rows).all():
            raise ValueError(f'{path}: expected one finite pose per exposure')
        q = rows[:, 4:]
        norms = np.linalg.norm(q, axis=1)
        if (not np.allclose(norms, 1., atol=1e-4)
                or not np.allclose(np.diff(rows[:, 0]), 1./HZ, rtol=0., atol=2e-6)):
            raise ValueError(f'{path}: invalid quaternions or timestamp order')
        x, y, z, w = (q / norms[:, None]).T
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, :3, :3] = np.stack([
            1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
            2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
            2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
        ], axis=1).reshape(count, 3, 3)
        poses[:, :3, 3] = rows[:, 1:4]
        # Flip the two camera axes only; preserve the common world and position.
        poses[:, :3, 1:3] *= -1
        result[robot] = poses
    return result


def unpack(archive: Path, destination: Path):
    """Extract only the required benchmark inputs to a fresh directory.

    Check archive size and each selected member's CRC. Never extract scene
    meshes, semantic masks, executables, symlinks or arbitrary path names.
    """
    name = archive.stem
    if name not in SCENES or archive.stat().st_size != _RELEASE[name][3]:
        raise ValueError(f'{archive}: unknown or incomplete release')
    scene = destination/name
    digest = sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    roots = [_directory(scene, robot).relative_to(destination) for robot in ROBOTS]
    with zipfile.ZipFile(archive) as source:
        scene.mkdir(parents=True, exist_ok=False)
        for info in source.infolist():
            path = Path(info.filename)
            if not any(path.is_relative_to(root) for root in roots):
                continue
            tail = '/'.join(path.parts[2:])
            if not re.fullmatch(r'(?:(?:rgb|depth)/[0-9]{6}\.png|(?:intrinsics|groundtruth)\.txt)', tail):
                continue
            if info.file_size > 2*1024**2:
                raise ValueError(f'Unexpected file size: {path}')
            dest = destination/path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(source.read(info))
    return dict(scene=name, sha256=digest.hexdigest(), agents=agents(scene))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('destination', type=Path)
    print(unpack(**vars(parser.parse_args())))
