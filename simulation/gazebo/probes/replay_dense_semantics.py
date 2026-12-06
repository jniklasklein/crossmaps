"""Zero-shot thing vs structural-surface hints for dense RGB-D part proposals.

The signed margin is a routing hint, not a calibrated probability. We neither
delete regions nor change the measured pose or original memberships. No oracle
labels, poses, mesh descriptions or simulator-specific object names are used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from replay_dense_observations import APP, DEFAULT_CACHE, STRIDE, frozen_index

OUT=Path('/private/tmp/crossmaps-dense-clip-routing-v1')
# Fixed general indoor supercategories, not names from the benchmark manifest.
THINGS=('an individual household item','a small piece of office equipment',
        'a piece of furniture','a decorative object','printed material',
        'a tool or accessory','a container for storing things','an appliance')
SURFACES=('a section of an empty floor','a flat painted wall','a wall corner',
          'an indoor ceiling','a wall molding or baseboard','a doorframe',
          'a patch of plain carpet','a repeating architectural surface texture')


def project(points,K,shape):
    p=np.asarray(points); p=p[np.isfinite(p).all(axis=1)&(p[:,2]>.05)]
    uv=p@K.T
    q=np.rint(uv[:,:2]/(STRIDE*uv[:,2:])).astype(int)
    good=((q>=0)&(q<shape[::-1])).all(axis=1)
    return q[good]


class Semantics:
    def __init__(self,device='cpu'):
        os.environ['HF_HUB_OFFLINE']='1'
        import torch
        sys.path.insert(0,str(APP))
        from clip_inference import load_clip_for_inference
        self.device=device
        self.model,self.prep,tok=load_clip_for_inference('MobileCLIP2-S2','dfndr2b',device)
        prompts=[f'a photo of {s}' for s in THINGS+SURFACES]
        with torch.inference_mode():
            e=self.model.encode_text(tok(prompts).to(device)).float()
            self.text=(e/e.norm(dim=1,keepdim=True)).cpu().numpy()

    def margin(self,features):
        f=np.asarray(features)
        normalized=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-6)
        logits=normalized@self.text.T
        return logits[:,:len(THINGS)].max(axis=1)-logits[:,len(THINGS):].max(axis=1)

    def transfer(self,frame,masks):
        """Reuse source crop CLIP only if its measured points occupy this region.

        Requiring bidirectional approximate coverage avoids borrowing a wall
        label for every object in front of it. Missing observations stay NaN.
        """
        out=np.full(len(masks),np.nan,np.float32); strength=np.zeros(len(masks),np.float32)
        meta=json.loads(str(frame['metadata'].item()));K=frame['K']
        for i,_ in enumerate(meta['surfaces']):
            p=frame[f's{i}_points_camera']; e=frame[f's{i}_clip']
            if e.shape!=(self.text.shape[1],) or np.linalg.norm(e)<.01: continue
            pix=project(p,K,masks.shape[1:]); pix=np.unique(pix,axis=0)
            if len(pix)<6:continue
            x,y=pix.T
            # Approximate dense extent of the sparse observed patch by its
            # convex support, without painting over the proposal mask.
            area=np.zeros(masks.shape[1:],np.uint8)
            cv2.fillConvexPoly(area,cv2.convexHull(pix.astype(np.int32)),1)
            inside=np.mean(masks[:,y,x],axis=1)
            ys,xs=np.where(area)
            hits=np.count_nonzero(masks[:,ys,xs],axis=1)
            sizes=np.count_nonzero(masks,axis=(1,2))
            agreement=np.sqrt(inside*hits/np.maximum(1,sizes))
            use=(inside>=.50)&(agreement>=.55)&(agreement>strength)
            if use.any():
                out[use]=self.margin(e[None])[0]; strength[use]=agreement[use]
        return out,strength

    def direct(self,bgr,masks):
        """Score square context crops with outside context dimmed (not black)."""
        import torch
        from PIL import Image
        images=[]
        for mask in masks:
            yy,xx=np.where(mask)
            if len(xx)==0:raise ValueError('empty mask')
            h,w=bgr.shape[:2]
            xc=(xx.min()+xx.max())*STRIDE/2; yc=(yy.min()+yy.max())*STRIDE/2
            side=min(max(h,w),max(40,int(STRIDE*1.45*max(np.ptp(xx)+1,np.ptp(yy)+1))))
            x,y=int(np.clip(xc-side/2,0,max(0,w-side))),int(np.clip(yc-side/2,0,max(0,h-side)))
            patch=bgr[y:y+side,x:x+side,::-1].copy()
            gh,gw=np.indices(patch.shape[:2])
            sub=mask[(gh+y)//STRIDE,(gw+x)//STRIDE]
            patch[~sub]=(.62*patch[~sub]+.38*128).astype(np.uint8)
            images.append(self.prep(Image.fromarray(patch)))
        if not images:return np.empty(0,np.float32)
        out=[]
        with torch.inference_mode():
            for j in range(0,len(images),8):
                f=self.model.encode_image(torch.stack(images[j:j+8]).to(self.device)).float().cpu().numpy()
                out.extend(self.margin(f))
        return np.asarray(out,np.float32)


def run(sim,cache,out,model,requests=None,sample_step=None):
    keys=frozen_index(sim)
    config=json.loads((sim/'coordinator-config.json').read_bytes())['perception']['parameters']
    if config.get('clip_model_name')!='MobileCLIP2-S2' or config.get('clip_pretrained')!='dfndr2b':
        raise ValueError('Archived CLIP embeddings must use the matching model')
    evidence=APP/'.runtime'/'collaboration'/('benchmark-'+sim.name)/'evidence'
    dest=out/sim.name;dest.mkdir(parents=True,exist_ok=True,mode=0o700)
    if requests is not None and not set(requests)<=set(keys):raise ValueError('Unknown requested capture')
    version=hashlib.sha256(Path(__file__).read_bytes()+model.text.tobytes()).hexdigest()
    for n,key in enumerate(keys):
        src=cache/sim.name/f'{key}.npz'
        sig=hashlib.sha256(src.read_bytes()).hexdigest()
        dst=dest/f'{key}.npz'
        with np.load(src,allow_pickle=False) as p:
            if str(p['frame_id'])!=key or int(p['stride'])!=STRIDE:raise ValueError('Frame mismatch')
            masks=p['masks']
        direct=np.full(len(masks),np.nan,np.float32); transferred=confidence=None
        if dst.is_file():
            with np.load(dst,allow_pickle=False) as d:
                if str(d['signature'])==sig and str(d['version'])==version:
                    direct,transferred,confidence=d['direct'],d['transferred'],d['confidence']
        ids=np.array(sorted(set((requests or {}).get(key,[]))),int)
        if sample_step and n%sample_step==0:ids=np.arange(len(masks))[::6]
        if len(ids) and (min(ids)<0 or max(ids)>=len(masks)):raise ValueError('Unknown proposal index')
        ids=ids[~np.isfinite(direct[ids])]
        if transferred is not None and not ids.size:continue
        with np.load(evidence/f'frame-{key}.npz',allow_pickle=False) as f:
            if transferred is None:transferred,confidence=model.transfer(f,masks)
            if len(ids):direct[ids]=model.direct(f['rgb'],masks[ids])
        with tempfile.NamedTemporaryFile(dir=dest,suffix='.npz',delete=False) as tmp:
            try:
                np.savez_compressed(tmp,direct=direct,transferred=transferred,confidence=confidence,
                                    frame_id=key,signature=sig,version=version)
                tmp.close();os.replace(tmp.name,dst)
            finally:Path(tmp.name).unlink(missing_ok=True)
        if (n+1)%20==0:print(sim.name,n+1,'/',len(keys),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+');p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--requests',type=Path,help='JSON {capture:[proposal_index,...]} for direct crop encoding, one run')
    p.add_argument('--sample-step',type=int,help='For validation, directly encode every sixth mask on every Nth frame')
    args=p.parse_args()
    if args.requests and len(args.runs)!=1:p.error('explicit requests are per run')
    import torch
    torch.set_num_threads(3);cv2.setNumThreads(1)
    model=Semantics(args.device)
    for r in args.runs:
        run(r,args.cache,args.out,model,json.loads(args.requests.read_bytes()) if args.requests else None,args.sample_step)
