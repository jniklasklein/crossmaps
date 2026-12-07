"""Cold, paired full local-fleet check of compute-only changes on consecutive inputs.

Native cold map per arm, shared identical immutable neural weights, interleaved
AB/BA by capture, ROS localhost only. End-to-end local service includes all
three neural models, fusion and native camera diagnostics, not collaborative
backend ingest or dashboard/transport latency. No ground truth is read.
"""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import tempfile
import time
from unittest.mock import patch
import numpy as np

from bench_exact_perception import digest, statistics
from replay_preassignment_dense import hooks, make_frame, mask_checksum, METHODS


def array_digest(value):
    a=np.asarray(value)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()


def run(clip,config_path,limit,include_contrast):
    import cv2, rclpy, torch
    from collab_config import load_config
    from collab_perception import PerceptionFleet
    cfg=load_config(config_path)
    if any(r.get('camera_relay',{}).get('mode')!='off' for r in cfg['robots']):
        raise ValueError('Only a simulator config with no real-robot camera relays is permitted')
    if not torch.backends.mps.is_available():raise RuntimeError('No MPS, do not mislabel device')
    dino=Path(torch.hub.get_dir())/'facebookresearch_dinov2_main'
    if not dino.is_dir():raise RuntimeError('Missing offline DINO repo')
    cfg['perception']['parameters'].update(dinov2_local_repo=str(dino),dinov2_allow_download=False)
    manifest_path=clip/'manifest.json'
    mani=json.loads(manifest_path.read_bytes())
    frames=sorted((int(x['stamp_ns']),r,i,x['path']) for r,seq in mani['robots'].items() for i,x in enumerate(seq[:limit],1))
    for k in ('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT'):os.environ.pop(k,None)
    arms=('stock','compute','compute_witness') if include_contrast else ('stock','compute')
    orders=list(itertools.permutations(arms))
    rows=[];differences={arm:{} for arm in arms[1:]}
    with tempfile.TemporaryDirectory(prefix='exact-fleet-ros-') as ros_dir,ExitStack() as cleanup:
        os.environ.update(ROS_LOG_DIR=ros_dir,ROS_LOCALHOST_ONLY='1',ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
            ROS_DOMAIN_ID='98',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        rclpy.init(args=[],domain_id=98);cleanup.callback(rclpy.shutdown)
        fleets={};nodes={}
        for arm in arms:
            config=copy.deepcopy(cfg);config['perception']['parameters'].update(
                clip_exact_crop_acceleration=(arm!='stock'))
            config['perception']['contrast_witnesses']=arm=='compute_witness'
            fleet=PerceptionFleet(config);cleanup.callback(fleet.close)
            if fleets:fleet._models=fleets['stock']._models
            fleets[arm]=fleet
            for r in mani['robots']:nodes[arm,r]=fleet._get_node(r,f'dense-replay-{r}')
        for idx,(stamp,r,seq,rel) in enumerate(frames):
            obs=make_frame(clip,mani,r,rel,seq,stamp)
            stats={};versions={}
            # Balance warm-up and order within each rover as well as overall.
            order=orders[(seq-1+(len(orders)//2 if r=='rover_b' else 0))%len(orders)]
            for arm in order:
                fleet=fleets[arm]; node=nodes[arm,r]; seen={}
                seed=(stamp//1000+(r=='rover_b'))%(2**31-1)
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed); cv2.setRNGSeed(seed)
                with ExitStack() as st:
                    hooks(st,node,seen)
                    st.enter_context(patch.object(node,'now_sec',return_value=stamp*1e-9))
                    torch.mps.synchronize(); start=time.perf_counter()
                    result=fleet.process(obs);torch.mps.synchronize()
                    elapsed=1000*(time.perf_counter()-start)
                pv=fleet.shared_projection(r,obs['session_id'])
                if not result['integration_allowed'] or pv is None:raise ValueError('Missing mapped projection')
                masks,sc=seen[METHODS[0]];vec,q=seen[METHODS[2]]
                versions[arm]=dict(masks=mask_checksum(masks,obs['depth'].shape),scores=array_digest(sc),
                    dino=array_digest(vec),quality=array_digest(q),clip=array_digest(seen[METHODS[3]]),
                    local_projection=[array_digest(pv.owners),list(pv.local_ids)],segments=result['segment_count'],
                    entities=result['entity_count'],global_descriptor=array_digest(result['global_descriptor']))
                stats[arm]=dict(elapsed_ms=elapsed,timings=result['timings_ms'],segments=result['segment_count'],entities=result['entity_count'])
                if arm=='compute_witness':
                    if 'contrast_witnesses' not in result:raise RuntimeError('Witness layer was not executed')
                    stats[arm]['witness']=result['contrast_witnesses']
            for arm in arms[1:]:
                for k,v in versions['stock'].items():
                    if v!=versions[arm][k]:differences[arm][k]=differences[arm].get(k,0)+1
            rows.append(dict(rover=r,stamp_ns=stamp,**stats))
            if (idx+1)%4==0:print(f'paired fleet {idx+1}/{len(frames)}',flush=True)
    return dict(schema=1,frames_per_rover=limit,ordered_views=len(rows),route=mani['route_profile'],
        manifest_sha256=digest(manifest_path),config_sha256=digest(config_path),esam_deferred_rasters=False,
        compared_fields=list(versions['stock']),frames_differing_by_field=differences,
        service_ms={arm:statistics([r[arm]['elapsed_ms'] for r in rows]) for arm in arms},frames=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('config',type=Path)
    p.add_argument('--frames-per-rover',type=int,default=8)
    p.add_argument('--include-contrast',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.frames_per_rover<1:p.error('Need at least one frame per rover')
    result=run(a.clip,a.config,a.frames_per_rover,a.include_contrast)
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))
