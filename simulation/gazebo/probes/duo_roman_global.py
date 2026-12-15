"""Accelerated E12 screen: same mapper global descriptor, no masks or local map.

Only for testing whether any RGB-D fit reaches the later scene decision.
This pass does not assign object IDs, confirm a link or need reference poses.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

import annex_features
import s3e_replay as e9
from s3e_replay import ev


def extract(folder, out, baseline):
    for key in ('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT'):
        os.environ.pop(key,None)
    with tempfile.TemporaryDirectory(prefix='duo-ros-') as scratch, ExitStack() as stack:
        os.environ.update(ROS_LOG_DIR=scratch,ROS_LOCALHOST_ONLY='1',
                          ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',ROS_DOMAIN_ID='97',
                          RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        import rclpy, torch
        from collab_config import load_config
        from collab_perception import PerceptionFleet, pooled_dino_descriptor
        cfg = load_config(annex_features.CONFIG)
        if not cfg['input']['use_sim_time'] or any(r['camera_relay']['mode']!='off' for r in cfg['robots']):
            raise ValueError('Expected offline profile without relays')
        repo = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main'
        if not repo.is_dir() or not (repo.parent/'checkpoints/dinov2_vits14_pretrain.pth').is_file():
            raise ValueError('Local DINOv2 cache required')
        cfg['perception']['parameters'].update(dinov2_local_repo=str(repo),dinov2_allow_download=False)
        rclpy.init(args=[],domain_id=97)
        stack.callback(rclpy.shutdown)
        fleet = PerceptionFleet(cfg)
        stack.callback(fleet.close)
        originals = {(f['robot_id'],f['stamp_ns']):f for f in e9.load(baseline)}
        frames = e9.load(folder,features=False)
        dense = []
        matches = []
        for f in frames:
            node = fleet._get_node(f['robot_id'],'offline')
            rgb = cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB)
            vec = pooled_dino_descriptor(node.compute_dinov2_dense_features(rgb))
            if vec.shape!=(384,) or not np.isfinite(vec).all() or np.linalg.norm(vec)<.99:
                raise ValueError('Invalid global descriptor')
            dense.append(vec)
            key = f['robot_id'],f['stamp_ns']
            if key in originals:
                old = originals.pop(key)
                if old['input_sha256'] != f['input_sha256']:
                    raise ValueError('Original capture bytes changed')
                matches.append(np.max(np.abs(old['global_descriptor']-vec)))
        if originals or not matches:
            raise ValueError('Expected complete embedded control')
        worst = float(max(matches))
        print(len(matches),'embedded controls, maximum descriptor difference',worst,flush=True)
        if worst>1e-5:
            raise ValueError('Different descriptors')
        with out.open('xb') as stream:
            np.savez_compressed(stream,global_descriptors=np.stack(dense),
                                ids=[f['id'] for f in frames],inputs=[f['input_sha256'] for f in frames],
                                matched=len(matches),worst=worst)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','out','baseline'):
        parser.add_argument(key,type=Path)
    extract(**vars(parser.parse_args()))
