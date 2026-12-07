"""Paired, alternated native EfficientSAM or CLIP input materialization benchmark.

Run with the project's inference Python. No ROS graph, GT, or other agents'
state. Source models and clocks are separate from Gazebo recording time.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from collections import OrderedDict, Counter
from types import SimpleNamespace

import numpy as np

APP = Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'
sys.path.insert(0,str(APP))
from collab_config import load_config
from collab_detail_regions import detail_regions
from replay_preassignment_dense import mask_checksum


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(rows):
    v=np.asarray(rows)
    return dict(mean=float(v.mean()),p50=float(np.median(v)),p95=float(np.percentile(v,95)))


def run(mode,clip,stock,config_path,every):
    import torch
    from crossmaps_v2_node import CrossMapsNode
    from cv2 import cvtColor, COLOR_BGR2RGB
    cfg=load_config(config_path)
    params=dict(esam_clip_batch_size=8,clip_dense_mask_weight=.70,clip_mask_embedding_variants='context',
        clip_context_margin_frac=.12,clip_context_bg_alpha=.35,clip_mask_min_crop_px=32,esam_variant='vitt',esam_checkpoint='',
        esam_input_max_side=640,esam_prompt_grid_x=10,esam_prompt_grid_y=6,esam_detail_prompts=0,
        esam_max_masks=36,esam_min_mask_area_px=400,esam_max_mask_area_frac=.75,esam_min_iou_pred=.65,
        esam_min_stability_score=.78,esam_stability_logit_offset=.05,esam_nms_iou=.8,esam_nms_containment=.97,
        esam_nms_containment_min_area_ratio=.7,min_depth_m=.2,max_depth_m=8.)
    params.update(cfg['perception']['parameters'])
    class Probe:
        get_parameter=lambda self,k:SimpleNamespace(value=params[k])
        segment=CrossMapsNode.segment_esam_masks
        init_esam=CrossMapsNode.init_esam
        get_logger=lambda self: SimpleNamespace(info=lambda *_:None,warn=print)
        filter_esam_masks=CrossMapsNode.filter_esam_masks
        make_esam_grid_prompts=CrossMapsNode.make_esam_grid_prompts
        crops=CrossMapsNode.compute_mask_embeddings_batched
        def _clip_encode_pil_batch(self, images, batch_size):
            self.images=images
            return np.ones((len(images),1),np.float32)
    probe=Probe()
    if mode=='sam':
        if not torch.backends.mps.is_available():raise RuntimeError('MPS required for native SAM benchmark')
        probe.device=torch.device('mps')
        probe.inference_lock=threading.Lock()
        probe.init_esam()
        if probe.esam_model is None:raise RuntimeError('Missing weights')
    manifest_path=clip/'manifest.json'
    mani=json.loads(manifest_path.read_bytes())
    frames=sorted((int(x['stamp_ns']),r,x['path']) for r,seq in sorted(mani['robots'].items()) for x in seq[::every])
    rows=[]; total=0; mismatches=0; stock_mismatch=0; warm=False
    caches={r:OrderedDict() for r in mani['robots']}; hits=Counter()
    for i,(stamp,r,rel) in enumerate(frames):
        with np.load(clip/rel,allow_pickle=False) as d:
            bgr=d['bgr']; depth=d['depth']
        with np.load(stock/'features'/r/f'{stamp}.npz',allow_pickle=False) as d:
            native=list(np.unpackbits(d['bits'],axis=-1,count=bgr.shape[1]).astype(bool))
            native_scores=d['scores']; expected=str(d['mask_sha'])
        rgb=cvtColor(bgr,COLOR_BGR2RGB)
        if mode=='crops':
            extra,_=detail_regions(bgr,depth,native,cfg['perception']['rgbd_detail_regions'],
                                    min_depth=float(params['min_depth_m']),max_depth=float(params['max_depth_m']))
            bank=[*native,*extra]
            if mask_checksum(bank,depth.shape)!=expected:raise ValueError('Different source masks in frozen replay')
        def once(fast):
            probe.images=[]
            params['clip_exact_crop_acceleration']=fast
            if mode=='sam':torch.mps.synchronize()
            t=time.perf_counter()
            if mode=='sam':
                if fast:
                    from esam_raster_trial import experimental_segment
                    masks,sc=experimental_segment(probe,rgb)
                else:masks,sc=probe.segment(rgb)
                torch.mps.synchronize()
            else:
                probe.crops(rgb,bank)
            ms=1000*(time.perf_counter()-t)
            if mode=='sam':
                result=[hashlib.sha256(np.packbits(m).tobytes()+s.tobytes()).hexdigest() for m,s in zip(masks,sc)]
                reference=[hashlib.sha256(np.packbits(m).tobytes()+s.tobytes()).hexdigest() for m,s in zip(native,native_scores)]
            else:
                result=[hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest() for im in probe.images]
                reference=None
            return ms,result,reference
        if not warm:
            once(False); once(True); warm=True
        order=[False,True] if i%2==0 else [True,False]
        times={}; values={}
        for fast in order:
            ms,result,reference=once(fast);times[fast]=ms;values[fast]=result
            if reference is not None and result!=reference:stock_mismatch+=1
        wrong=len(values[False])!=len(values[True]) or values[False]!=values[True]
        if mode=='crops':
            cache=caches[r]
            # Counterfactual exact reuse of complete crop inputs. Check before
            # insertion: a duplicate from *this* frame is not a temporal hit.
            temporal=sum(key in cache for key in values[False])
            hits[r]+=temporal
            for key in values[False]:
                cache[key]=None; cache.move_to_end(key)
                if len(cache)>512:cache.popitem(last=False)
        mismatches+=wrong;total+=len(values[False])
        rows.append(dict(rover=r,stamp_ns=stamp,count=len(values[False]),equal=not wrong,legacy_ms=times[False],optimized_ms=times[True]))
    return dict(schema=1,mode=mode,route=mani['route_profile'],manifest_sha256=digest(manifest_path),
        config_sha256=digest(config_path),sampling_every_per_rover=every,ordered_views=len(rows),items=total,
        frames_with_different_outputs=mismatches,arms_disagreeing_with_frozen_control=stock_mismatch if mode=='sam' else None,
        legacy_ms=statistics([x['legacy_ms'] for x in rows]),optimized_ms=statistics([x['optimized_ms'] for x in rows]),
        paired_savings_ms=statistics([x['legacy_ms']-x['optimized_ms'] for x in rows]),
        prior_capture_exact_crop_hits_512_per_rover=sum(hits.values()) if mode=='crops' else None,frames=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('crops','sam'));p.add_argument('clip',type=Path)
    p.add_argument('stock',type=Path);p.add_argument('config',type=Path)
    p.add_argument('--every',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.every<1:p.error('Sampling must be positive')
    result=run(a.mode,a.clip,a.stock,a.config,a.every)
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='frames'},indent=2))
