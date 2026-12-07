"""Pipeline challenge: measure a few repeatable fresh RGB-D proposals with the real local mapper.

Run AFTER record/paired/birth in replay_preassignment_dense. Original masks and
neural outputs are frozen; only NEW masks are pooled and encoded. The pose
guard, local fusion, DINO pooling for map-dependent footprints, object birth,
and storage all run normally. No Gazebo annotations are loaded.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import tempfile
import time
from unittest.mock import patch

import numpy as np

from replay_preassignment_dense import METHODS,digest,load_features,make_frame,mask_checksum,persist
from warp_repeatable_details import RepeatableDetails


def expand_measured(small,depth):
    """Grid samples are [::4,::4]; do not assign unknown or contradictory current depths."""
    h,w=depth.shape; yy=(np.arange(h)+2)//4; xx=(np.arange(w)+2)//4
    yy=np.minimum(yy,small.shape[1]-1);xx=np.minimum(xx,small.shape[2]-1)
    sample=depth[::4,::4][yy[:,None],xx]
    with np.errstate(invalid='ignore'):
        valid=(depth>0)&np.isfinite(depth)&np.isfinite(sample)&(sample>0)&(np.abs(depth-sample)<.025+.01*depth)
    return [s[yy[:,None],xx]&valid for s in small]


def run(clip,work,configpath,use_birth):
    import cv2, rclpy, torch
    import collab_perception as cp
    from collab_config import load_config
    manifest=json.loads((clip/'manifest.json').read_bytes())
    base=json.loads((work/'record.json').read_bytes())
    inputs=sorted((int(row['stamp_ns']),r,i,row['path']) for r,rows in manifest['robots'].items()
                  for i,row in enumerate(rows,1))
    if (digest(configpath)!=base['config_sha256'] or digest(clip/'manifest.json')!=base['manifest_sha256']
            or [digest(clip/x[3]) for x in inputs]!=base['input_sha256']):
        raise ValueError('Frozen tensors do not belong to these inputs')
    config=load_config(configpath)
    if set(manifest['robots'])!={'rover_a','rover_b'} or any(r.get('camera_relay',{}).get('mode')!='off'
                                                             for r in config['robots']):
        raise ValueError('Simulated rovers only')
    repo=Path(torch.hub.get_dir())/'facebookresearch_dinov2_main'
    if not repo.is_dir() or not torch.backends.mps.is_available(): raise RuntimeError('Need cached models and MPS')
    config['perception']['parameters'].update(dinov2_local_repo=str(repo),dinov2_allow_download=False)
    config['perception'].update(preassignment_depth_warp=True,compact_warp_birth=use_birth,
                                compact_birth_disjoint_veto=False)
    name='warp_repeatable_birth' if use_birth else 'warp_repeatable'; out=work/name; out.mkdir(exist_ok=False)
    for key in ('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT'):
        os.environ.pop(key,None)
    rows=[]; base_details=cp.detail_regions
    with tempfile.TemporaryDirectory(prefix='preassign-detail-ros-') as scratch,ExitStack() as cleanup:
        os.environ.update(ROS_LOG_DIR=scratch,ROS_LOCALHOST_ONLY='1',ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                          ROS_DOMAIN_ID='97',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        rclpy.init(args=[],domain_id=97);cleanup.callback(rclpy.shutdown)
        fleet=cp.PerceptionFleet(config);cleanup.callback(fleet.close)
        nodes={r:fleet._get_node(r,f'dense-replay-{r}') for r in manifest['robots']}
        policies={r:RepeatableDetails() for r in manifest['robots']}
        for index,(stamp,r,seq,rel) in enumerate(inputs):
            f=make_frame(clip,manifest,r,rel,seq,stamp); node=nodes[r]
            cache,mask_sha=load_features(work/'features'/r/f'{stamp}.npz',stamp)
            extra=[]; additional_ms={}; original_count=len(cache[METHODS[3]])
            def propose(bgr,z,masks,budget,**kw):
                native,priors=base_details(bgr,z,masks,budget,**kw)
                full=list(masks)+list(native)
                if mask_checksum(full,z.shape)!=mask_sha: raise ValueError('Native proposal bank changed')
                t=time.perf_counter()
                fresh=policies[r].select(bgr,z,f['K'],f['T_local_camera'],stamp,
                                         np.stack([m[::4,::4] for m in full]))
                extra.extend(expand_measured(fresh,z))
                additional_ms['selection_and_expand']=1000*(time.perf_counter()-t)
                return list(native)+extra, list(priors)+[.70]*len(extra)
            orig_pool=node.compute_dinov2_mask_embeddings; orig_clip=node.compute_mask_embeddings_batched
            seen_pool=False
            def pool(masks,dense,**kw):
                nonlocal seen_pool
                if seen_pool:return orig_pool(masks,dense,**kw)  # dynamic map-specific footprints
                seen_pool=True
                if len(masks)!=original_count+len(extra):raise ValueError('Unexpected proposal count')
                d,q=cache[METHODS[2]]
                if not extra:return d,q
                de,qe=orig_pool(extra,dense,**kw);return np.concatenate((d,de)),np.concatenate((q,qe))
            def encode(rgb,masks,**kw):
                c=cache[METHODS[3]]
                if len(masks)!=len(c)+len(extra):raise ValueError('Wrong number of CLIP rows')
                if not extra:return c
                t=time.perf_counter()
                e=orig_clip(rgb,extra,**kw);torch.mps.synchronize()
                additional_ms['clip_extra']=1000*(time.perf_counter()-t)
                return np.concatenate((c,e))
            seed=(stamp//1000+(r=='rover_b'))%(2**31-1)
            np.random.seed(seed);random.seed(seed);cv2.setRNGSeed(seed);torch.manual_seed(seed)
            with (patch.object(cp,'detail_regions',propose),
                  patch.object(node,METHODS[0],return_value=cache[METHODS[0]]),
                  patch.object(node,METHODS[1],return_value=cache[METHODS[1]]),
                  patch.object(node,METHODS[2],pool),patch.object(node,METHODS[3],encode),
                  patch.object(node,'now_sec',return_value=stamp*1e-9)):
                torch.mps.synchronize();t=time.perf_counter(); result=fleet.process(f);torch.mps.synchronize()
                elapsed=1000*(time.perf_counter()-t)
            if not result['integration_allowed'] or 'preassignment_warp' not in result:raise RuntimeError('Invalid treatment capture')
            persist(out,node,fleet,f,result,cache)
            rows.append(dict(robot=r,stamp_ns=stamp,added=len(extra),cached_service_ms=elapsed,
                             added_stages_ms=additional_ms,warp=result['preassignment_warp']))
            if (index+1)%16==0:print(name,index+1,'/',len(inputs),flush=True)
    with (out/'service.json').open('x') as out_json:json.dump(rows,out_json,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('work',type=Path)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--guarded-birth',action='store_true')
    a=p.parse_args();run(a.clip,a.work,a.config,a.guarded_birth)
