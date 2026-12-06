"""Extra local mask proposals from *this* registered RGB-D capture.

The proposal is not an entity, a cross-rover vote, or synthetic depth. Limit
the native-grid work and only hand the usual local mapper a few silhouettes.
"""
import math

import cv2
import numpy as np


def detail_regions(bgr, depth, masks, budget, *, min_depth=.2, max_depth=8.):
    if not budget:
        return [], []
    if type(budget) is not int or not 0 <= budget <= 12:
        raise ValueError("RGB-D detail budget must be an integer from 0 to 12")
    if depth.ndim != 2 or bgr.shape != (*depth.shape,3) or bgr.dtype != np.uint8:
        raise ValueError("Expected registered BGR and axial depth")
    h,w=depth.shape
    if min(h,w)<12 or depth.size>2073600:
        return [], []
    step=max(2, math.ceil(max(h/160,w/256)))
    z=np.ascontiguousarray(depth[::step,::step],dtype=np.float32)
    gh,gw=z.shape
    valid=np.isfinite(z)&(z>min_depth)&(z<max_depth)
    z=np.where(valid,z,0)
    lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB).astype(np.float32)
    def edges(a,b):
        return (np.linalg.norm(lab[a]-lab[b],axis=2),
                np.abs(z[a]-z[b])/np.maximum(.45,np.minimum(z[a],z[b])),valid[a]&valid[b])
    ch,dh,vh=edges(np.s_[:,:-1],np.s_[:,1:])
    cv,dv,vv=edges(np.s_[:-1,:],np.s_[1:,:])
    existing=[np.asarray(m[::step,::step],bool) for m in masks if m is not None and m.shape==(h,w)]
    existing_areas=[np.count_nonzero(m) for m in existing]
    kernel=np.ones((3,3),np.uint8)
    far=cv2.dilate(z,kernel)>z+np.maximum(.035,.012*z)
    options=[]
    for color,delta in ((29,.028),(17,.045),(75,.013)):
        lattice=np.zeros((2*gh-1,2*gw-1),np.uint8)
        lattice[::2,::2]=valid
        lattice[::2,1::2]=(ch<color)&(dh<delta)&vh
        lattice[1::2,::2]=(cv<color)&(dv<delta)&vv
        _,conn,stats,_=cv2.connectedComponentsWithStats(lattice,connectivity=4)
        labels=conn[::2,::2]
        # Use footprint in measured pixels, not in the connectivity lattice.
        counts=np.bincount(labels.ravel(),minlength=len(stats))
        eligible=np.flatnonzero((counts>=max(14,220//(step*step)))&(counts<.22*z.size))
        # Large/high-support components first; bound work in heavily textured rooms.
        for k in eligible[np.argsort(-counts[eligible],kind='stable')[:100]]:
            if k==0: continue
            xx,yy,ww,hh=stats[k,:4]
            x,y=(xx+1)//2,(yy+1)//2
            r,b=(xx+ww+1)//2,(yy+hh+1)//2
            n=int(counts[k])
            if min(r-x,b-y)<3 or n < .17*(r-x)*(b-y): continue
            roi=np.s_[y:b,x:r]
            patch=labels[roi]==k
            rim=patch & ~cv2.erode(patch.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            boundary=np.count_nonzero(far[roi]&rim)/max(1,rim.sum())
            if boundary<.13: continue  # texture on an uninterrupted wall is not an object
            # Do not steal an existing silhouette or join two contained neighbors.
            contained=0; redundant=False
            for eam,es in zip(existing,existing_areas):
                inter=np.count_nonzero(patch & eam[roi])
                if inter/max(1,n+es-inter)>.53 or (inter/n>.87 and es<2.6*n):
                    redundant=True; break
                if es>=.18*n and inter/max(es,1)>.85: contained+=1
            if redundant or contained>=2: continue
            rank=.53*min(1,boundary/.65)+.26*min(1,n/150)+.21*min(1,n/((r-x)*(b-y)*.7))
            options.append((rank,int(k),x,y,r,b,n,patch))
    chosen=[]
    for row in sorted(options,key=lambda p:(-p[0],p[3],p[2],p[1])):
        _,_,x,y,r,b,n,m=row
        duplicate=False
        for _,_,u,v,c,d,area,other in chosen:
            l,t,rr,bb=max(x,u),max(y,v),min(r,c),min(b,d)
            if l>=rr or t>=bb: continue
            overlap=np.count_nonzero(m[t-y:bb-y,l-x:rr-x]&other[t-v:bb-v,l-u:rr-u])
            if overlap/min(n,area)>.72:
                duplicate=True; break
        if not duplicate:
            chosen.append(row)
            if len(chosen)>=budget: break
    # Nearest-neighbor expansion is anchored to the sampled [::step] grid.
    # Check each native pixel against its own measured depth to avoid drawing
    # the near object's mask across silhouettes or holes.
    full=[]; scores=[]
    for rank,_,x,y,r,b,n,m in chosen:
        native=np.zeros((h,w),bool)
        roi=np.s_[y*step:min(b*step,h),x*step:min(r*step,w)]
        d=depth[roi]; height,width=d.shape
        def expand(a):
            return a.repeat(step,0).repeat(step,1)[:height,:width]
        zz=expand(z[y:b,x:r])
        native[roi]=expand(m)&np.isfinite(d)&(d>min_depth)&(d<max_depth)&(np.abs(d-zz)<.035+.025*zz)
        if np.count_nonzero(native)>=160:
            full.append(native)
            # Ranking prior for local point ownership, NOT a learned SAM IoU.
            scores.append(float(.60+.19*rank))
    return full,scores
