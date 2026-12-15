"""Report per-clip Aria tracking on every frame, separately from link recovery."""
import argparse
import json
from pathlib import Path

import numpy as np

import aria_adapter as aria


def align(est, ref):
    """Rigid translation RMSE with one SE(3) fit, no reflection or scale."""
    x,y = np.asarray(est),np.asarray(ref)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or len(x)<3:
        raise ValueError('Need matching trajectories')
    a,b = x-x.mean(0), y-y.mean(0)
    u,_,v = np.linalg.svd(a.T@b)
    R = u @ np.diag([1.,1.,np.sign(np.linalg.det(u@v))]) @ v
    return float(np.sqrt(np.mean(np.sum((a@R-b)**2,axis=1))))


def trajectory(room, folder, j):
    aria.cv2.setNumThreads(1)
    aria.cv2.setRNGSeed(20261215)
    motion = aria.Motion(aria.K,aria.R_LEVEL_CAMERA)
    poses = []
    for i in range(aria.FRAMES):
        color,depth = aria.read_pair(room/f'agent_{j}'/'results',i)
        stamp = 1_000_000_000+round(i*1e9/30)
        T,epoch,_ = motion.step(stamp*1e-9,color,depth,[])
        if epoch:
            raise ValueError('Tracking reset')
        T = T.copy()
        T[2,3] += aria.HEIGHT_M
        if i%aria.STRIDE==0:
            with np.load(folder/'captures'/f'{aria.ROBOTS[j]}_{i:05d}.npz') as original:
                if not np.allclose(T,original['T_local_camera'],atol=1.e-7,rtol=0.):
                    raise ValueError('Tracking does not match the retained poses')
        poses.append(T)
    return np.stack(poses)


def run(root, baseline, out):
    results = {}
    for scene in ('room0','room1'):
        room = root/scene
        release = aria.release_info(room)
        tracks = [trajectory(room,baseline/scene,j) for j in range(3)]
        ref = [aria.load_reference(room/f'agent_{j}'/'traj.txt') for j in range(3)]
        rmse = [align(x[:,:3,3], y[:,:3,3])*100 for x,y in zip(tracks,ref)]
        results[scene] = dict(release=release,frames_per_agent=aria.FRAMES,
                              rigid_local_cm=rmse,mean_cm=float(np.mean(rmse)))
        print(scene,rmse,flush=True)
    with out.open('x') as stream:
        json.dump(results,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','baseline','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
