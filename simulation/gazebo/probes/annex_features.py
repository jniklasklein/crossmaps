"""Cold per-block Gazebo survey through the production local semantic mapper.

No adapters, radio, shared identities or label input. The poses are controlled
camera placements in local coordinates; motion gating is explicitly disabled.
Use the ROS Humble Python environment with offline model caches and MPS.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np


APP = Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'
CONFIG = APP / 'config' / 'collaborative_gazebo.json'
sys.path.insert(0, str(APP))


def jobs(directory):
    queue = []
    for path in directory.glob('*.npz'):
        with np.load(path, allow_pickle=False) as data:
            index, robot, block = (data[key].item() for key in ('index','robot','block'))
            if (type(index) is not int or index < 0 or type(block) is not int
                    or robot not in ('rover_a','rover_b')):
                raise ValueError(f'Invalid index, robot or block: {path.name}')
        queue.append((index,robot,block,path))
    if not queue or len({j[0] for j in queue}) != len(queue):
        raise ValueError('Need a nonempty survey with unique acquisition indices')
    return sorted(queue)


def observation(path, robot, session, seq):
    with np.load(path, allow_pickle=False) as data:
        # Gazebo RGB; PerceptionFleet's transport convention is BGR.
        return dict(robot_id=robot, session_id=session, seq=seq,
                    stamp_ns=seq * 2_000_000_000, calibration_id='survey-' + robot,
                    rgb=np.ascontiguousarray(data['rgb'][...,::-1]), depth=data['depth'],
                    K=data['K'], T_local_camera=data['T_local_camera'])


def scoped(owner, namespace):
    if owner is None:
        return None
    # Keep structural exclusions in the native object summary codec.
    value = str(owner)
    for prefix in ('floor:', 'wall:', 'mask:'):
        if value.startswith(prefix):
            return prefix + namespace + ':' + value[len(prefix):]
    return namespace + ':' + value


def vector(value, width):
    if value is None:
        return np.empty(0, np.float32)
    vec = np.asarray(value, np.float32)
    if vec.shape != (width,) or not np.isfinite(vec).all() or not np.linalg.norm(vec):
        raise ValueError(f'Invalid {width}D observation vector: {vec.shape}')
    return vec


def encode(path, result, namespace):
    if not result['map_integrated'] or result['inference_reused']:
        raise ValueError('Need a fresh mapped observation for every survey view')
    robot = result['robot_id']
    surfaces = []
    metadata = dict(id=path.stem, robot_id=robot, source_id=robot+':survey',
                    session_id='survey', feature_space_id=result['feature_space_id'],
                    surfaces=surfaces, mask_count=result['mask_count'],
                    segment_count=result['segment_count'], entity_count=result['entity_count'],
                    timings_ms=result['timings_ms'], input_sha256=sha256(path.read_bytes()).hexdigest())
    arrays = dict(global_descriptor=vector(result['global_descriptor'],384))
    if not arrays['global_descriptor'].size:
        raise ValueError('No DINO image descriptor')
    for i, row in enumerate(result['surfaces']):
        surfaces.append(dict(local_id=scoped(row['local_id'],namespace),
                             entity_id=scoped(row.get('entity_id'),namespace),
                             recognition_only=bool(row.get('recognition_only',False)),
                             quality=float(row['quality']), support_points=int(row['support_points'])))
        arrays[f's{i}_points_camera'] = np.asarray(row['points_camera'],np.float32)
        arrays[f's{i}_dino'] = vector(row.get('dino'),384)
        arrays[f's{i}_clip'] = vector(row.get('clip'),512)
    arrays['metadata'] = json.dumps(metadata, allow_nan=False)
    return arrays


def run(directory, out):
    queue = jobs(directory)
    for key in ('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT'):
        os.environ.pop(key,None)
    with tempfile.TemporaryDirectory(prefix='annex-ros-') as scratch, ExitStack() as stack:
        os.environ.update(ROS_LOG_DIR=scratch,ROS_LOCALHOST_ONLY='1',
                          ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',ROS_DOMAIN_ID='98',
                          RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        import cv2, rclpy, torch
        from collab_config import load_config
        from collab_perception import PerceptionFleet
        cfg = load_config(CONFIG)
        if not cfg['input']['use_sim_time'] or any(r['camera_relay']['mode']!='off' for r in cfg['robots']):
            raise ValueError('Only the simulator profile is permitted')
        if not torch.backends.mps.is_available():
            raise RuntimeError('No Apple MPS device')
        hub = Path(torch.hub.get_dir())
        repo = hub / 'facebookresearch_dinov2_main'
        if not repo.is_dir() or not (hub/'checkpoints/dinov2_vits14_pretrain.pth').is_file():
            raise RuntimeError('Offline DINOv2 cache required')
        cfg['pose_guard']['enabled'] = False
        cfg['perception']['parameters'].update(dinov2_local_repo=str(repo),dinov2_allow_download=False)
        rclpy.init(args=[],domain_id=98)
        stack.callback(rclpy.shutdown)
        fleet = PerceptionFleet(cfg)
        stack.callback(fleet.close)
        out.mkdir(exist_ok=False)
        # A session change in PerceptionFleet destroys only that rover's old
        # node, retaining shared immutable weights and no old map or tracks.
        last, sequences, spaces = {}, {}, set()
        for i, (index,robot,block,path) in enumerate(queue,1):
            if last.get(robot) != block:
                if (robot,block) in sequences:
                    raise ValueError('Re-entered a finished block; use a new block ID')
                sequences[robot,block] = 0
                last[robot] = block
            sequences[robot,block] += 1
            seq = sequences[robot,block]
            name = sha256(f'{robot}:{block}'.encode()).hexdigest()[:16]
            obs = observation(path,robot,name,seq)
            seed = 20261215 + seq
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            cv2.setRNGSeed(seed)
            node = fleet._get_node(robot,name)
            start = time.monotonic()
            with patch.object(node,'now_sec',return_value=obs['stamp_ns']*1e-9):
                result = fleet.process(obs)
                torch.mps.synchronize()
            elapsed = time.monotonic() - start
            spaces.add(result['feature_space_id'])
            if len(spaces)!=1:
                raise ValueError('Incompatible encoders across survey')
            arrays = encode(path,result,name)
            with (out / path.name).open('xb') as stream:
                np.savez_compressed(stream, **arrays)
            print(f"{i}/{len(queue)} {path.stem} · {result['mask_count']} masks · "
                  f"{len(result['surfaces'])} surfaces · {elapsed:.3f}s", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.directory,args.out)
