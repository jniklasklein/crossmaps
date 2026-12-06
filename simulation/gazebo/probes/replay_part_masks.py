"""Recreate bounded same-capture SAM evidence for checkpoint-only part-group replays.

No Gazebo labels, masks, poses or scorer imports. Cache stores only production
SAM masks, not group votes, so changing the decision rule cannot reuse old votes.
Original checkpoint and live map are never written.
"""
from collections import defaultdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

SIM=Path(__file__).resolve().parents[1]
APP=SIM.parents[1]/'crossmaps_dino_experimental'
sys.path.insert(0,str(APP))
from collab_membership import delayed_memberships
from collab_part_groups import mask_pairs_from_pixels, part_mask_requests


def surface_pixels(points,K,h,w):
    p=np.asarray(points)
    if p.ndim!=2 or p.shape[1]!=3: return np.empty((0,2),int)
    p=p[np.isfinite(p).all(axis=1)&(p[:,2]>0)]
    proj=p@np.asarray(K).T
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        uv=np.rint(proj[:,:2]/proj[:,2:])
    return uv[((uv>=0)&(uv<[w,h])).all(axis=1)].astype(np.int64)


def _cache_key(cfg,frames):
    from segment_coverage import Segmenter, CrossMapsNode, build_efficient_sam
    import torch, PIL
    model=APP.parent/'weights/efficient_sam_vitt.pt'
    package=Path(inspect.getfile(build_efficient_sam)).parent
    sources=sorted(package.rglob('*.py'))
    preprocess=[getattr(CrossMapsNode,n) for n in ('segment_esam_masks','make_esam_grid_prompts','filter_esam_masks','_mask_iou')]
    from crossmaps_v2_node import detail_prompts
    digest=hashlib.sha256()
    for path in [model,*sources]: digest.update(path.read_bytes())
    for fn in [Segmenter,*preprocess,detail_prompts]: digest.update(inspect.getsource(fn).encode())
    digest.update(json.dumps([cfg, sorted(f['id'] for f in frames),str(torch.__version__),PIL.__version__,np.__version__, 'BGR->RGB:CPU2:v1'],sort_keys=True).encode())
    return digest.hexdigest()[:24]


def _subset(requests,index,cap):
    """Balance over rover and candidate pairs if an offline inference budget is exceeded."""
    rovers=defaultdict(set)
    for fid in requests: rovers[index[fid]['robot_id']].add(fid)
    chosen=[]
    for robot,remaining in sorted(rovers.items()):
        counts=defaultdict(int)
        for _ in range(min(len(remaining),cap)):
            best=min(remaining,key=lambda f:(-sum(1/(1+counts[p]) for p in sorted(requests[f])),f))
            chosen.append(best); remaining.remove(best)
            for p in requests[best]: counts[p]+=1
    return chosen


def attach_part_masks(frames,sim_dir):
    import cv2, torch
    from segment_coverage import Segmenter
    sim_dir=Path(sim_dir);run=sim_dir.name
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run): raise ValueError('Need explicit timestamped run')
    cfg=json.loads((sim_dir/'coordinator-config.json').read_bytes())['perception']['parameters']
    if cfg.get('esam_variant','vitt')!='vitt' or cfg.get('esam_checkpoint'):
        raise ValueError('Require local default EfficientSAM ViTT checkpoint')
    cfg={k:cfg.get(k,v) for k,v in Segmenter.defaults.items()}
    # With live capture-time mask votes, use them unchanged; this path
    # reconstructs evidence ONLY for frames lacking that optional metadata.
    index={f['id']:f for f in frames}
    requests=part_mask_requests(frames,delayed_memberships(frames))
    requests={k:v for k,v in requests.items() if 'part_mask_pairs' not in index[k]}
    selected=_subset(requests,index,36)
    key=_cache_key(cfg,frames)
    root=Path(tempfile.gettempdir())/('crossmaps-part-masks-'+str(os.getuid()))/run/key
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    print(f'SAM {run}: requested {len(requests)} captures; selected {len(selected)}; cache {root}',file=sys.stderr,flush=True)
    model=None; enriched={}; hits=joint=apart=queried=joint_retrieved=apart_retrieved=0
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for i,fid in enumerate(selected,1):
        f=index[fid]; bgr=np.ascontiguousarray(f['rgb']); h,w=bgr.shape[:2]
        if not re.fullmatch('[a-f0-9]{20}',fid): raise ValueError('Malformed capture id')
        photo=hashlib.sha256(memoryview(bgr)).hexdigest()[:16]; target=root/f'{fid}-{photo}.npz'
        if target.is_file():
            with np.load(target,allow_pickle=False) as z:
                masks=np.unpackbits(z['packed'],axis=1,count=h*w).reshape(-1,h,w).astype(bool)
            hits+=1
        else:
            if model is None: model=Segmenter(cfg)
            masks,_=model.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            bits=(np.packbits(np.stack(masks).reshape(len(masks),h*w),axis=1) if len(masks)
                  else np.zeros((0,(h*w+7)//8),dtype='uint8'))
            with tempfile.NamedTemporaryFile(dir=root,suffix='.npz',delete=False) as out:
                try:
                    np.savez_compressed(out,packed=bits)
                    out.close();os.replace(out.name,target)
                finally:
                    Path(out.name).unlink(missing_ok=True)
        # All retained surfaces can invalidate a common enclosing mask,
        # including ones that are not under consideration as a candidate.
        pixels={str(s['local_id']):surface_pixels(s['points_camera'],f['K'],h,w) for s in f['surfaces']}
        votes=mask_pairs_from_pixels(masks,pixels)
        joint+=sum(v['joint'] for v in votes);apart+=sum(v['separate'] for v in votes)
        queried+=len(requests[fid]); retrieved=[v for v in votes if tuple(sorted(v['local_ids'])) in requests[fid]]
        joint_retrieved+=sum(v['joint'] for v in retrieved);apart_retrieved+=sum(v['separate'] for v in retrieved)
        enriched[fid]=dict(f,part_mask_pairs=votes)
        print(f'SAM {run}: {i}/{len(selected)}, {len(masks)} masks, {len(votes)} pair votes',file=sys.stderr,flush=True)
    print(f'SAM {run}: {hits} cache hits, {joint} joint / {apart} separate raw votes (all surfaces); '
          f'{joint_retrieved} joint / {apart_retrieved} separate among {queried} requested pair-views',file=sys.stderr,flush=True)
    return [enriched.get(f['id'],f) for f in frames]
