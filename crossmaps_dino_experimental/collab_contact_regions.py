"""Complementary RGB-D silhouettes for touching or narrow source-local parts.

No object labels, predicted poses or other rover inputs. These are *only*
proposals; the caller separately checks measured metric extent, repeated
local ownership, descriptors and cross-rover RGB-D evidence.
"""
import cv2
import numpy as np


def candidates(bgr, depth, step):
    z = depth[::step, ::step]
    h, w = z.shape
    if max(h,w)>320 or h*w>320*192:
        return []
    valid = np.isfinite(z) & (z>.18) & (z<7.)
    lab = cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]), cv2.COLOR_BGR2LAB).astype(np.float32)
    kernel = np.ones((3,3), np.uint8)
    def gradients(a,b):
        return (valid[a] & valid[b], np.linalg.norm(lab[a]-lab[b],axis=-1),
                np.abs(z[a]-z[b])/(.42+np.minimum(z[a],z[b])))
    horizontal=gradients(np.s_[:,:-1], np.s_[:,1:])
    vertical=gradients(np.s_[:-1,:], np.s_[1:,:])
    prepared=[]
    for chroma,jump in ((10,.010),(18,.018),(30,.027)):
        lattice=np.zeros((2*h-1,2*w-1),np.uint8); lattice[::2,::2]=valid
        for sl,(v,c,d) in ((np.s_[::2,1::2],horizontal),(np.s_[1::2,::2],vertical)):
            lattice[sl]=v & (c<chroma) & (d<jump)
        _,g,stats,_=cv2.connectedComponentsWithStats(lattice,connectivity=4)
        labels=g[::2,::2];counts=np.bincount(labels.ravel(),minlength=len(stats))
        ids=np.flatnonzero((counts>=12)&(counts<=.09*z.size));ids=ids[ids!=0]
        for rid in ids[np.argsort(-counts[ids],kind='stable')[:256]]:
            x,y,ww,hh=stats[rid,:4]
            x0=max(0,x//2-2);y0=max(0,y//2-2)
            x1=min(w,(x+ww)//2+3);y1=min(h,(y+hh)//2+3)
            if min(y1-y0,x1-x0)<6:continue
            p=labels[y0:y1,x0:x1]==rid; area=counts[rid]
            if p.mean()<.18:continue
            rim=p & ~cv2.erode(p.astype('u1'),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            local=z[y0:y1,x0:x1];bg=np.where(np.isfinite(local)&~p,local,0.)
            front=rim & (cv2.dilate(bg,np.ones((5,5),np.uint8))>local+.045)
            ratio=front.sum()/max(1,rim.sum())
            if ratio<.12:continue
            quality=.50*min(.8,ratio)+.30*min(1.,p.mean()/.65)+.20*min(1.,area/90)
            ys,xs=np.nonzero(p)
            flat=(ys+y0)*w+(xs+x0)
            prepared.append((quality,y0,x0,rid,flat))
    chosen=[]
    for _,_,_,_,flat in sorted(prepared,key=lambda a:(-a[0],a[1],a[2],a[3]))[:384]:
        if any(np.intersect1d(other,flat,assume_unique=True).size>.72*min(other.size,flat.size)
               for other in chosen):continue
        chosen.append(flat)
        if len(chosen)>=96:break
    return chosen
