"""E28: every exposure goes through the same causal RGB-D odometry.
A fixed 1.5 Hz semantic clock follows the production 30 Hz input budget.
No reference trajectories, labels or previously estimated maps are opened.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
import aria_adapter as aria
from s3e_motion import Motion

HZ, STRIDE = 30, 20
SEED = 20261215


def spec(scene):
    if scene.name in aria.ROOM_HASHES:
        return {r: aria.FRAMES for r in aria.ROBOTS}, aria.K
    import replica28
    return replica28.agents(scene), replica28.K


def sample(scene, robot, i):
    if scene.name in aria.ROOM_HASHES:
        return aria.read_pair(scene/f'agent_{aria.ROBOTS.index(robot)}'/'results', i)
    import replica28
    return replica28.read_pair(scene, robot, i)


def stream(scene, robot, j, count, K, out):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    motion = Motion(K, aria.R_LEVEL_CAMERA)
    poses, resets, digest = [], [], sha256()
    for i in range(count):
        stamp = 1_000_000_000 + round(i * 1e9/HZ)
        bgr, depth = sample(scene, robot, i)
        digest.update(bgr.tobytes())
        digest.update(depth.tobytes())
        pose, epoch, diag = motion.step(stamp * 1e-9, bgr, depth, [])
        if epoch:
            resets.append([i, diag['reason']])
            break  # never bridge a lost motion frame to a new local origin
        pose[2,3] += aria.HEIGHT_M
        poses.append(pose)
        if i % STRIDE == 0:
            with (out/'captures'/f'{robot}_{i:05d}.npz').open('xb') as f:
                np.savez_compressed(f, rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),
                                    depth=depth, K=K, T_local_camera=pose, epoch=epoch,
                                    robot=robot, index=stamp*4+j, stamp_ns=stamp, block=epoch)
    return dict(robot=robot, frames=count, poses=np.asarray(poses).tolist(),
                resets=resets, input_digest=digest.hexdigest())


def prepare(scene, out):
    counts, K = spec(scene)
    out.mkdir(exist_ok=False)
    (out/'captures').mkdir()
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(stream, scene, r, j, count, K, out)
                for j,(r,count) in enumerate(counts.items())]
        results = [job.result() for job in jobs]
    status = 'lost' if any(r['resets'] for r in results) else 'complete'
    info = dict(name=scene.name, hz=HZ, stride=STRIDE, K=K.tolist(),
                agents=results, status=status)
    (out/'motion.json').write_text(json.dumps(info, allow_nan=False))
    print(scene.name, [(r['robot'], len(r['poses']), r['resets']) for r in results],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    prepare(args.scene, args.output)
