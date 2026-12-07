"""Causal pre-ID depth-warp A/B on an identical, frozen RGB-D sequence.

record: run the unmodified fleet, exporting the live frontend's exact numeric
outputs, local ownership, and production backend inputs. paired: replay those
same neural outputs into TWO fresh local fleets, one with the opt-in geometry
change. Alternate which arm goes first per capture. Both use the fixture clock
for evidence aging and separate, initially empty local maps. No live topics,
world poses, scene names or simulator labels are used by the mapper.

Run record first; each optional mode writes new scratch subdirectories.
birth: compact segment births alone or together with the warp allocator;
veto: whole-segment births plus disjoint-mask veto; fine: 7.5 cm semantic voxels
with/without allocator vs unchanged 15 cm control (no special births);
footprint: measured footprint-only hypotheses with no global coarse-ID birth.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

from compare_dense_frame_warp import sample_rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_npz(root, robot, stamp, **data):
    target=root/robot/f'{stamp}.npz'
    target.parent.mkdir(exist_ok=True,parents=True)
    with target.open('xb') as fd: np.savez_compressed(fd,**data)


def make_frame(clip, manifest, robot, rel, seq, stamp):
    with np.load(clip/rel,allow_pickle=False) as d:
        if int(d['stamp_ns'])!=stamp: raise ValueError('Input timestamp mismatch')
        f={k:d[k] for k in ('depth','K','T_local_camera')}
        f['rgb']=d['bgr']
    return dict(f,robot_id=robot,session_id=f'dense-replay-{robot}',seq=seq,stamp_ns=stamp,
                calibration_id='clip_'+hashlib.sha256(f['K'].tobytes()).hexdigest()[:16],
                T_camera_base=np.linalg.inv(manifest['T_base_camera'][robot]))


METHODS=('segment_esam_masks','compute_dinov2_dense_features',
         'compute_dinov2_mask_embeddings','compute_mask_embeddings_batched')


def hooks(stack,node,seen,*,cached=None):
    """Intercept actual neural outputs; no stateful local map call is stubbed."""
    for name in METHODS:
        native=getattr(node,name)
        def capture(*args,_name=name,_native=native,**kw):
            # The mapper also pools dense tokens over its *own evolving map
            # footprints*. Only the first pool over sensor masks is common;
            # all later (state-dependent) calls must run against this arm.
            if _name in seen:
                if _name=='compute_dinov2_mask_embeddings':return _native(*args,**kw)
                raise RuntimeError(f'Duplicate inference call: {_name}')
            seen[_name]=_native(*args,**kw) if cached is None else cached[_name]
            return seen[_name]
        stack.enter_context(patch.object(node,name,capture))


def save_features(path,robot,stamp,seen,shape,full_masks):
    masks, scores=seen[METHODS[0]]
    dense=seen[METHODS[1]]
    dino,q=seen.get(METHODS[2],(np.empty((0,0),np.float32),np.empty(0,np.float32)))
    clips=seen.get(METHODS[3],np.empty((0,0),np.float32))
    if full_masks and (len(dino)!=len(full_masks) or len(clips)!=len(full_masks)):
        raise ValueError('Missing sensor mask embeddings')
    bits=np.packbits(np.asarray(masks,bool).reshape(-1,*shape),axis=-1)
    checksum=mask_checksum(full_masks,shape)
    write_npz(path,robot,stamp,bits=bits,shape=np.asarray(shape),scores=scores,tokens=dense['features'],
              meta=json.dumps(dense['meta']),dino=dino,quality=q,clip=clips,
              mask_sha=checksum,stamp_ns=stamp)


def mask_checksum(masks,shape):
    # Include dimensions/count in case trailing packed zero bits coincide.
    h=hashlib.sha256(np.array([len(masks),*shape],dtype='<i8').tobytes())
    for m in masks:h.update(np.packbits(m,axis=-1).tobytes())
    return h.hexdigest()


def load_features(path,stamp):
    with np.load(path,allow_pickle=False) as d:
        if int(d['stamp_ns'])!=stamp: raise ValueError('Different frozen input stamp')
        masks=list(np.unpackbits(d['bits'],axis=-1,count=int(d['shape'][1])).astype(bool))
        return {METHODS[0]:(masks,d['scores']),METHODS[1]:dict(features=d['tokens'],meta=json.loads(str(d['meta']))),
                METHODS[2]:(d['dino'],d['quality']),METHODS[3]:d['clip']}, str(d['mask_sha'])


def persist(arm,node,fleet,frame,f,stages,step=4,write_proposals=False):
    from preassign_shared import save_capture
    r,t=frame['robot_id'],frame['stamp_ns']
    save_capture(arm/'shared_inputs',f)
    if not f['integration_allowed']:return []
    pv=fleet.shared_projection(r,frame['session_id'])
    if pv is None or pv.stamp_ns!=t: raise ValueError('Missing fresh native camera ownership')
    ix,vals,_,_=sample_rows(f,f['surfaces'])
    seg_vox=getattr(node,'seg_support_voxels',{})
    seg_ids=[str(s['local_id']) for s in f['surfaces'] if str(s['local_id']).isdecimal()]
    write_npz(arm/'rasters',r,t,owners=pv.owners[::step,::step],local_ids=np.asarray(pv.local_ids,str),
              stamp_ns=t,measured_ix=ix,measured_ids=vals[:,0],seg_ids=np.asarray(seg_ids,dtype=str),
              seg_vox=np.asarray([len(seg_vox.get(int(i),())) for i in seg_ids],np.int32))
    ctx,header=node.last_segment_projection_context
    ts=header.stamp
    if ts.sec*10**9+ts.nanosec!=t or ctx.get('observation_seq')!=frame['seq']:
        raise ValueError('Stale native source masks')
    masks=ctx['masks']
    if len(masks)!=f['mask_count']:raise ValueError('Mask count mismatch')
    if write_proposals:
        grid=np.asarray([m[::step,::step] for m in masks],bool).reshape(
            len(masks),*frame['depth'][::step,::step].shape)
        write_npz(arm/'proposals',r,t,bits=np.packbits(grid,axis=-1),width=grid.shape[-1],
                  n_esam=len(stages[METHODS[0]][0]),step=step,stamp_ns=t)
    return masks


def run(mode,clip,work,configpath,force_cpu=False):
    import cv2
    import rclpy
    import torch
    from collab_config import load_config
    from collab_perception import PerceptionFleet
    manifest=json.loads((clip/'manifest.json').read_bytes())
    config=load_config(configpath)
    if set(manifest['robots'])!={'rover_a','rover_b'} or any(
        r.get('camera_relay',{}).get('mode')!='off' for r in config['robots']):
        raise ValueError('Only an isolated, paired simulator profile is supported')
    repo=Path(torch.hub.get_dir())/'facebookresearch_dinov2_main'
    if not repo.is_dir():raise ValueError('DINO offline cache unavailable')
    config['perception']['parameters'].update(dinov2_local_repo=str(repo),dinov2_allow_download=False)
    if not force_cpu and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; do not silently benchmark on CPU')
    frames=sorted((int(x['stamp_ns']),r,i,x['path']) for r,rows in manifest['robots'].items()
                  for i,x in enumerate(rows,1))
    rosnames=('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT')
    for k in rosnames:os.environ.pop(k,None)
    profiles={'record':('control',),'paired':('replay_control','warp'),
              'birth':('birth_only','warp_birth'),'veto':('warp_birth_veto',),
              'fine':('coarse_control','fine_control','fine_warp'),'footprint':('warp_footprint',)}[mode]
    for name in profiles:(work/name).mkdir(exist_ok=False)
    if mode!='record':
        frozen=json.loads((work/'record.json').read_bytes())
        if (frozen['manifest_sha256']!=digest(clip/'manifest.json') or frozen['config_sha256']!=digest(configpath)
            or frozen['input_sha256']!=[digest(clip/x[3]) for x in frames]):
            raise ValueError('Cache/fixture/config mismatch')
    records=[]
    using_mps=torch.backends.mps.is_available()
    def sync():
        if using_mps:torch.mps.synchronize()
    with tempfile.TemporaryDirectory(prefix='preassign-ros-') as ros_dir, ExitStack() as cleanup:
        os.environ.update(ROS_LOG_DIR=ros_dir,ROS_LOCALHOST_ONLY='1',ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                          ROS_DOMAIN_ID='97',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        rclpy.init(args=[],domain_id=97)
        cleanup.callback(rclpy.shutdown)
        fleets={}; nodes={}
        import copy
        init=time.perf_counter()
        for name in profiles:
            cfg=copy.deepcopy(config)
            cfg['perception']['preassignment_depth_warp']=name in ('warp','warp_birth','warp_birth_veto','fine_warp','warp_footprint')
            if mode=='fine':cfg['perception']['parameters']['voxel_size_m']=.075 if name.startswith('fine_') else .15
            cfg['perception']['compact_warp_birth']=mode in ('birth','veto')
            cfg['perception']['compact_birth_disjoint_veto']=mode=='veto'
            cfg['perception']['compact_warp_footprint']=mode=='footprint'
            fleet=PerceptionFleet(cfg); cleanup.callback(fleet.close)
            if fleets:fleet._models=next(iter(fleets.values()))._models
            fleets[name]=fleet
            for r in manifest['robots']:
                node=nodes[name,r]=fleet._get_node(r,f'dense-replay-{r}')
                if not all(getattr(node,k,None) is not None for k in ('esam_model','model','dinov2_model')):
                    raise RuntimeError('All production models must load')
        init_ms=1000*(time.perf_counter()-init)
        for fid,(stamp,r,seq,rel) in enumerate(frames):
            frame=make_frame(clip,manifest,r,rel,seq,stamp)
            record=dict(robot=r,stamp_ns=stamp,seq=seq)
            # Reverse by per-rover capture, not alternating just by rover.
            order=profiles if seq%2 else tuple(reversed(profiles))
            if mode=='fine':order=profiles[(seq-1)%3:]+profiles[:(seq-1)%3]
            for name in order:
                cached,checksum=(None,None) if mode=='record' else load_features(work/'features'/r/f'{stamp}.npz',stamp)
                seen={}; node=nodes[name,r]; fleet=fleets[name]
                seed=(stamp//1000+(r=='rover_b'))%(2**31-1)
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);cv2.setRNGSeed(seed)
                geometry_times=Counter()
                with ExitStack() as st:
                    hooks(st,node,seen,cached=cached)
                    if name in ('warp','warp_birth','warp_birth_veto','birth_only','fine_warp','warp_footprint'):
                        from collab_preassignment_warp import PreassignmentWarp
                        stages=['begin','proposals','commit']
                        if mode in ('birth','veto'):stages.append('compact_witnesses')
                        if mode=='footprint':stages.append('footprints')  # includes its own witnesses
                        for k in stages:
                            fn=getattr(PreassignmentWarp,k)
                            def timed(*args,_fn=fn,_k=k,**kw):
                                tic=time.perf_counter()
                                try:return _fn(*args,**kw)
                                finally:geometry_times[_k]+=1000*(time.perf_counter()-tic)
                            st.enter_context(patch.object(PreassignmentWarp,k,timed))
                    st.enter_context(patch.object(node,'now_sec',return_value=stamp*1e-9))
                    sync(); start=time.perf_counter()
                    f=fleet.process(frame)
                    sync(); ms=1000*(time.perf_counter()-start)
                if name in ('warp','warp_birth','warp_birth_veto','birth_only','fine_warp','warp_footprint') and f['integration_allowed'] and 'preassignment_warp' not in f:
                    raise RuntimeError('Treatment not active: missing native pre-assignment diagnostics')
                masks=persist(work/name,node,fleet,frame,f,seen,write_proposals=name=='control')
                if checksum is not None and mask_checksum(masks,frame['depth'].shape)!=checksum:
                    raise ValueError('Raw mask proposals diverged across paired arms')
                if mode=='record':save_features(work/'features',r,stamp,seen,frame['depth'].shape,masks)
                record[name]=dict(ms=ms,accepted=bool(f['integration_allowed']),masks=int(f['mask_count']),
                                  diag=f.get('preassignment_warp',{}),timings=f['timings_ms'],
                                  preassign_stage_ms=dict(geometry_times))
                if mode=='fine':
                    record[name]['voxel_memory']=dict(side_m=float(node.voxel_size),
                        label_cells=len(node.voxel_segment_id),short_term_cells=len(node.vox_stm_w),
                        long_term_cells=len(node.vox_ltm_w),segments=len(node.seg_w),entities=len(node.entity_memory.records))
            records.append(record)
            if (fid+1)%8==0:print(mode,fid+1,'/',len(frames),flush=True)
    payload=dict(schema=1,mode=mode,frames=records,init_ms=init_ms,device='mps' if using_mps else 'cpu',
                 manifest_sha256=digest(clip/'manifest.json'),config_sha256=digest(configpath),
                 input_sha256=[digest(clip/x[3]) for x in frames])
    with (work/f'{mode}.json').open('x') as out:json.dump(payload,out,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('record','paired','birth','veto','fine','footprint'));p.add_argument('clip',type=Path)
    p.add_argument('work',type=Path);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--allow-cpu',action='store_true')
    a=p.parse_args()
    if '.runtime' in a.work.resolve().parts:p.error('Do not write experiment outputs into a run')
    run(a.mode,a.clip.resolve(),a.work.resolve(),a.config.resolve(),a.allow_cpu)
