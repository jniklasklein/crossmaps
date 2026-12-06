"""Offline RGB-D region proposals on retained route captures; no oracle input to predict().

Each row of 'masks' is a reversible part, sampled at pixels [::4,::4] of
the original image (not at resized pixel centers). Overlapping hypotheses are
intentional; these are not automatically accepted scene graph entities.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np

SIM = Path(__file__).resolve().parents[1]
APP = SIM.parents[1] / 'crossmaps_dino_experimental'
DEFAULT_CACHE = Path('/private/tmp/crossmaps-dense-observations-v1')
STRIDE = 4
MAX_MASKS = 96
RUN_BYTES = 64 * 1024**2
CACHE_BYTES = 256 * 1024**2


def _components(valid, h_edges, v_edges):
    # Represent adjacent pixel relationships explicitly rather than dilating
    # foreground: diagonally touching objects do not become one component.
    h,w = valid.shape
    lattice = np.zeros((2*h-1,2*w-1), np.uint8)
    lattice[::2,::2] = valid
    lattice[::2,1::2] = h_edges & valid[:,:-1] & valid[:,1:]
    lattice[1::2,::2] = v_edges & valid[:-1] & valid[1:]
    return cv2.connectedComponents(lattice,connectivity=4)[1][::2,::2]


def predict(bgr, depth):
    """Deterministic multiscale color/axial-range regions. No world coordinates."""
    if bgr.dtype!=np.uint8 or bgr.shape!=(*depth.shape,3) or depth.ndim!=2 or depth.size>4096**2:
        raise ValueError('Expected aligned BGR8 + axial depth image')
    rgb=np.ascontiguousarray(cv2.GaussianBlur(bgr,(5,5),1.2)[::STRIDE,::STRIDE])
    z=np.ascontiguousarray(depth[::STRIDE,::STRIDE],dtype=np.float32)
    ok=np.isfinite(z)&(z>.05)
    z=np.where(ok,z,0)
    lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB).astype(np.float32)
    horiz=[(slice(None),slice(None,-1)),(slice(None),slice(1,None))]
    vert=[(slice(None,-1),slice(None)),(slice(1,None),slice(None))]
    def diffs(edge):
        a,b=edge
        color=np.linalg.norm(lab[a]-lab[b],axis=-1)
        dz=np.abs(z[a]-z[b])
        # Axial depth changes within a single slanted planar face. Increasing
        # range widens the tolerance but never overwrites an invalid return.
        return color,dz/np.maximum(.45,np.minimum(z[a],z[b]))
    (ch,dh),(cv,dv)=map(diffs,[horiz,vert])
    partitions=[]
    for c,d,name in [(15,.035,'rgbd-fine'),(32,.025,'rgbd-coarse'),(90,.012,'depth-layers')]:
        partitions.append((name,_components(ok,(ch<c)&(dh<d),(cv<c)&(dv<d))))
    segmentation=getattr(getattr(cv2,'ximgproc',None),'segmentation',None)
    if not hasattr(segmentation,'createGraphSegmentation'):
        raise RuntimeError('Dense replay requires OpenCV with contrib/ximgproc; use the project ROS Python.')
    graph=segmentation.createGraphSegmentation(sigma=.5,k=110,min_size=14)
    partitions.append(('color-graph',graph.processImage(rgb)+1))
    proposals=[]
    for name,labels in partitions:
        sizes=np.bincount(labels.ravel())
        for tag in np.flatnonzero((sizes>=12)&(sizes<=.48*z.size)):
            if tag==0:continue
            yy,xx=np.where((labels==tag)&ok)
            n=len(xx)
            if n<12 or n<.65*sizes[tag]: continue
            x0,x1=int(xx.min()),int(xx.max())+1
            y0,y1=int(yy.min()),int(yy.max())+1
            if x1-x0<3 or y1-y0<3:continue
            patch=(labels[y0:y1,x0:x1]==tag)&ok[y0:y1,x0:x1]
            compact=n/patch.size
            if compact<.08: continue
            # Prefer compact, spatially supported regions but keep small and
            # partially clipped observations; a separate method admits texture.
            score=(.5*min(1.,compact/.70)+.25*min(1.,n/65)
                   +.15*(1-min(.8,n/(.5*z.size)))+.10*(name!='depth-layers'))
            proposals.append((score,name,(x0,y0,x1,y1),n,patch))
    kept=[]
    for p in sorted(proposals,key=lambda t:-t[0]):
        _,_,(x,y,u,v),n,m=p
        duplicate=False
        for _,_,(a,b,c,d),count,other in kept:
            if min(n,count)<.82*max(n,count):continue
            l,r,t,s=max(a,x),min(c,u),max(y,b),min(d,v)
            if l>=r or t>=s:continue
            intersect=np.count_nonzero(m[t-y:s-y,l-x:r-x]&other[t-b:s-b,l-a:r-a])
            if intersect>=.82*(n+count-intersect):
                duplicate=True;break
        if not duplicate:
            kept.append(p)
            if len(kept)>=MAX_MASKS:break
    masks=np.zeros((len(kept),*z.shape),bool)
    for i,(_,_,(x,y,u,v),_,m) in enumerate(kept): masks[i,y:v,x:u]=m
    return masks,np.asarray([p[0] for p in kept],np.float32),np.asarray([p[1] for p in kept],dtype='U20')


def frozen_index(run):
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run.name): raise ValueError('Explicit run required')
    # Use only capture IDs from the route-end cohort, never oracle poses or IDs.
    index=json.loads((run/'probe-keyframe-truth.json').read_bytes())
    keys=sorted(index['frames'])
    if (index['run_id']!=run.name or not 0<len(keys)==index['associated']==index['retained']<=2048
            or not all(re.fullmatch('[a-f0-9]{20}',k) for k in keys)): raise ValueError('Invalid frozen index')
    return keys


def check_budget(run_size,cache_size,before,after):
    if run_size+after-before>RUN_BYTES or cache_size+after-before>CACHE_BYTES:
        raise RuntimeError('Dense replay cache budget reached. Recordings are untouched. '
                           'Move or clear only completed dense-proposal scratch folders.')


def generate(run, cache=DEFAULT_CACHE):
    keys=frozen_index(run)
    root=Path(cache)/run.name
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    version=hashlib.sha256(Path(__file__).read_bytes()+cv2.__version__.encode()).hexdigest()
    evidence=APP/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence'
    # One generator per cache root; never prune other experiments' evidence.
    cache_size=sum(p.stat().st_size for p in Path(cache).glob('*/*.npz'))
    run_size=sum(p.stat().st_size for p in root.glob('*.npz'))
    for i,key in enumerate(keys):
        path=evidence/f'frame-{key}.npz'
        target=root/f'{key}.npz'
        signature=hashlib.sha256(path.read_bytes()).hexdigest()
        if target.exists():
            with np.load(target,allow_pickle=False) as z:
                if str(z['source_digest'])==signature and str(z['version'])==version: continue
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata'].item()))
            if meta['id']!=key: raise ValueError('Mismatched frame id')
            masks,scores,methods=predict(z['rgb'],z['depth'])
        with tempfile.NamedTemporaryFile(dir=root,suffix='.npz',delete=False) as f:
            try:
                np.savez_compressed(f,masks=masks,scores=scores,methods=methods,
                                    source_digest=signature,version=version,stride=STRIDE,frame_id=key)
                f.close()
                after=os.stat(f.name).st_size
                before=target.stat().st_size if target.exists() else 0
                check_budget(run_size,cache_size,before,after)
                os.replace(f.name,target)
                run_size+=after-before;cache_size+=after-before
            finally:
                Path(f.name).unlink(missing_ok=True)
        if (i+1)%20==0: print(f'{run.name} {i+1}/{len(keys)}',flush=True)
    print(f'{run.name} {len(keys)} caches ready: {root}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+');p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    args=p.parse_args()
    cv2.setNumThreads(1)
    for run in args.runs: generate(run,args.cache)
