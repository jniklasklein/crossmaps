"""Causal recovery of compact, source-local object observations from RGB-D.

An independent camera mask is a detection, not an object. Keep a short track
of measured silhouettes; corroborate them by *visible surface* reprojection.
Only current, supported sites may be assigned. History never paints the image.
Does not modify the source map or supply correspondences to shared matching.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from collab_contrast_witness import _parts


def _different(a, b):
    return (np.linalg.norm(a[:3, 3]-b[:3, 3]) >= .055
            or a[:3, 2] @ b[:3, 2] < math.cos(math.radians(4)))


def _world(x, y, d, k, pose):
    cam = np.column_stack(((x-k[0,2])*d/k[0,0], (y-k[1,2])*d/k[1,1], d))
    return (cam @ pose[:3,:3].T + pose[:3,3]).astype(np.float32)


def _project(xyz, k, pose):
    q = (xyz-pose[:3,3]) @ pose[:3,:3]
    d = q[:,2]
    den = np.maximum(d,.03)
    return (np.rint(k[0,0]*q[:,0]/den+k[0,2]).astype(np.int32),
            np.rint(k[1,1]*q[:,1]/den+k[1,2]).astype(np.int32), d)


@dataclass(eq=False)
class _View:
    center: np.ndarray
    points: np.ndarray
    span: float
    color: np.ndarray
    depth: np.ndarray  # cropped measured envelope only; zero outside
    x: int
    y: int
    k: np.ndarray
    pose: np.ndarray
    native: object

    def contains(self, xyz):
        x,y,d = _project(xyz,self.k,self.pose)
        x -= self.x; y -= self.y
        h,w = self.depth.shape
        ok = (x>=0)&(x<w)&(y>=0)&(y<h)&(d>.18)
        seen = np.zeros(len(x), bool)
        seen[ok] = np.abs(self.depth[y[ok], x[ok]]-d[ok]) < (.035+.012*d[ok])
        return seen


@dataclass(eq=False)
class _Detection:
    view: _View
    mask: np.ndarray
    area: int
    relief: float


@dataclass(eq=False)
class _Track:
    name: str
    views: list
    last: int
    free: int = 0
    promoted: bool = False


def _competing(r, proposals, lab):
    # Two distinct contained hypotheses, or a strong internal material step,
    # are reasons to abstain. A difference in colour is not proof of two IDs.
    sub=[]
    for q in proposals:
        if .10*r.area <= q.area <= .80*r.area and (q.mask&r.mask).sum()>=.92*q.area:
            if any((v.mask&q.mask).sum()<.09*min(v.area,q.area) for v in sub):
                return True
            sub.append(q)
    y,x=np.nonzero(r.mask); sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    m=r.mask[sl]; b=lab[sl].astype(np.float32)
    low,high=np.percentile(b[m],[15,85],axis=0)
    axis=int(np.argmax(high-low))
    if high[axis]-low[axis]<24:
        return False
    side=b[:,:,axis]>(high[axis]+low[axis])/2
    if min((side&m).sum(),((~side)&m).sum()) < .16*r.area:
        return False
    edges=strong=0
    for a,c in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])):
        edge=m[a]&m[c]&(side[a]!=side[c])
        delta=b[a][edge]-b[c][edge]
        edges+=len(delta);strong+=int(((delta**2).sum(axis=1)>18**2).sum())
    return strong>=4 and strong>=.55*edges


def _candidates(raw, names, masks, z, k, pose, rgb):
    totals=dict(zip(*np.unique(raw[raw>0],return_counts=True)))
    back=cv2.dilate(np.where(np.isfinite(z),z,0),np.ones((5,5),np.uint8))
    erode=np.ones((3,3),np.uint8); result=[]
    for mask in masks[:96]:
        if not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=z.shape:continue
        for m in _parts(mask,z):
            y,x=np.nonzero(m); ymin,ymax=int(y.min()),int(y.max()); xmin,xmax=int(x.min()),int(x.max())
            if (min(ymin,xmin,z.shape[0]-1-ymax,z.shape[1]-1-xmax)<1 or
                min(ymax-ymin,xmax-xmin)<3 or (ymax-ymin+1)*(xmax-xmin+1)>8192):continue
            sl=np.s_[ymin:ymax+1,xmin:xmax+1]; crop=m[sl]
            rim=crop & ~cv2.erode(crop.astype(np.uint8),erode,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            relief=float(np.mean(back[sl][rim]>z[sl][rim]+.045))
            if relief<.14:continue
            idx=np.linspace(0,len(y)-1,min(len(y),128),dtype=int)
            world=_world(x[idx],y[idx],z[y[idx],x[idx]],k,pose)
            span=float(np.linalg.norm(np.ptp(np.percentile(world,[5,95],axis=0),axis=0)))
            if not .045<=span<=1.2:continue
            colors=rgb[y[idx],x[idx]]
            vec=np.sqrt(np.concatenate([np.bincount(c//16,minlength=16) for c in colors.T]).astype(np.float32))
            vec/=max(1e-8,np.linalg.norm(vec))
            val,n=np.unique(raw[y,x][raw[y,x]>0],return_counts=True)
            native=None
            if n.size:
                j=int(n.argmax()); slot=int(val[j])
                if n[j]>=max(7,.5*len(y),.78*totals[slot]) and n.sum()-n[j]<=.05*len(y):
                    native=names[slot-1] if names else str(slot)
            v=_View(np.median(world,axis=0),world,span,vec,np.where(crop,z[sl],0),
                    xmin,ymin,k,pose,native)
            result.append(_Detection(v,m,len(y),relief))
    unique=[]
    for r in sorted(result,key=lambda r:(-r.relief,-r.area)):
        if any(min(r.area,q.area)>=.74*max(r.area,q.area) and
               (r.mask&q.mask).sum()>.82*min(r.area,q.area) for q in unique):continue
        unique.append(r)
        if len(unique)>=24:break
    lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB)
    return [r for r in unique if not _competing(r,unique,lab)]


def _match(a,b):
    scale=min(a.span,b.span)
    if (scale<.54*max(a.span,b.span) or np.linalg.norm(a.center-b.center)>.04+.34*scale
            or a.color @ b.color < .86):return 0.
    p=float(b.contains(a.points).mean())
    if p<.48:return 0.
    q=float(a.contains(b.points).mean())
    if q<.48 or max(p,q)<.73:return 0.
    return .67*min(p,q)+.33*max(p,q)


def _free_space(view,z,k,pose):
    x,y,d=_project(view.points,k,pose)
    ok=(x>=0)&(y>=0)&(x<z.shape[1])&(y<z.shape[0])&(d>.18)
    if ok.sum()<.70*len(ok):return False
    measured=z[y[ok],x[ok]]
    return np.count_nonzero(np.isfinite(measured)&(measured>d[ok]+.08+.02*d[ok]))>.70*len(ok)


def _contested_surface(region, raw, z, k):
    """A missing middle band of ownership is not a physical object boundary.

    Abstain if nearby measured depth connects this candidate to appreciable
    positive ownership, OR its rim disappears behind a close known surface.
    In particular, an occlusion is not evidence that the region is a new,
    separate object; this function never *assigns* the occluding owner's ID.
    """
    yy,xx=np.nonzero(region.mask)
    radius=int(np.clip(np.ceil(.17*k[0,0]/np.median(z[yy,xx])),2,16))
    y0=max(0,int(yy.min())-radius);y1=min(z.shape[0],int(yy.max())+radius+1)
    x0=max(0,int(xx.min())-radius);x1=min(z.shape[1],int(xx.max())+radius+1)
    roi=np.s_[y0:y1,x0:x1]; tags=raw[roi]; m=region.mask[roi]; d=z[roi]
    if not np.any(tags>0):return False
    near=cv2.dilate(m.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8)).astype(bool)
    valid=np.isfinite(d)&(d>.18)&near
    h,w=m.shape; edges=np.zeros((h*2-1,w*2-1),np.uint8);edges[::2,::2]=valid
    for dst,a,b in ((np.s_[1::2,::2],np.s_[:-1,:],np.s_[1:,:]),(np.s_[::2,1::2],np.s_[:,:-1],np.s_[:,1:])):
        edges[dst]=valid[a]&valid[b]&(np.abs(d[a]-d[b])<.025+.015*np.minimum(d[a],d[b]))
    cc=cv2.connectedComponents(edges,connectivity=4)[1][::2,::2]
    cid=cc[yy[0]-y0,xx[0]-x0]
    competitors=tags[(cc==cid)&(tags>0)]
    if len(competitors) and np.unique(competitors,return_counts=True)[1].max()>=max(7,.075*region.area):
        return True
    rim=m&~cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT).astype(bool)
    ry,rx=np.nonzero(rim);occ=np.zeros(len(rx),bool)
    for dx,dy in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)):
        ty=np.clip(ry+dy,0,h-1);tx=np.clip(rx+dx,0,w-1)
        separation=d[ry,rx]-d[ty,tx]
        occ|=(~m[ty,tx])&(tags[ty,tx]>0)&(separation>.025)&(separation<.25)
    return occ.sum()>=max(6,.20*len(rx))


class ObjectRecovery:
    """Instantiate once per robot/session. Native certainty has precedence."""
    def __init__(self):
        self._next=0
        self.reset_continuity()

    def reset_continuity(self):
        self.tracks={}
        self._stamp=None
        self._cal=None
        self.diagnostics={}

    def observe(self, *,stamp,depth,K,pose,bgr,owners,local_ids=(),masks=(),step=4,calibration=None):
        raw=np.asarray(owners); names=tuple(map(str,local_ids)); stamp=int(stamp)
        self.diagnostics={}
        if self._stamp is not None and stamp<=self._stamp:return raw,names
        if (not isinstance(step,(int,np.integer)) or not 1<=step<=16 or
            not isinstance(depth,np.ndarray) or depth.ndim!=2 or raw.shape!=depth[::step,::step].shape or
            raw.dtype.kind!='i' or raw.size>160000 or raw.size==0 or
            not isinstance(bgr,np.ndarray) or bgr.dtype!=np.uint8 or bgr.shape!=(*depth.shape,3) or
            np.shape(pose)!=(4,4) or np.shape(K)!=(3,3) or not np.isfinite(pose).all() or
            not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0):
            return raw,names
        max_slot=max(int(raw.max(initial=0)),-int(raw.min(initial=0))-1)
        if ((names and max_slot>len(names)) or max_slot>8192 or len(set(names))!=len(names)
            or any(n.startswith('object:local:') for n in names)):
            return raw,names
        if self._cal!=calibration:self.reset_continuity()
        self._stamp,self._cal=stamp,calibration
        pose=np.array(pose,dtype=np.float64,copy=True)
        k=np.array(K,dtype=np.float64,copy=True);k[:2]/=step
        z=np.ascontiguousarray(depth[::step,::step],dtype=np.float32);rgb=bgr[::step,::step]
        for key,tr in list(self.tracks.items()):
            tr.free=tr.free+1 if _free_space(tr.views[0],z,k,pose) else 0
            if tr.free>=2 or stamp-tr.last>90_000_000_000:del self.tracks[key]
        regs=_candidates(raw,names,masks,z,k,pose,rgb)
        keys=list(self.tracks)
        scores=np.zeros((len(regs),len(keys)),np.float32)
        for i,r in enumerate(regs):
            for j,key in enumerate(keys):
                tr=self.tracks[key]
                scores[i,j]=max(_match(r.view,v) for v in tr.views)
        claims=[]; matches=0; ambiguous=0; contested=0
        for i,r in enumerate(regs):
            if not keys or not scores[i].any():
                if len(self.tracks)<64:
                    self._next+=1
                    self.tracks[self._next]=_Track(f'object:local:{self._next}',[r.view],stamp)
                continue
            j=int(scores[i].argmax())
            competitor=max(np.max(np.delete(scores[i],j),initial=0),np.max(np.delete(scores[:,j],i),initial=0))
            if scores[i,j]-competitor<.10:ambiguous+=1;continue
            tr=self.tracks[keys[j]];matches+=1;tr.last=stamp
            valid=[v for v in tr.views if _match(r.view,v)>0]
            independent=[v for v in valid if _different(v.pose,pose)]
            tr.promoted=tr.promoted or bool(independent)
            if tr.promoted and valid:
                seen={v.native for v in tr.views if v.native is not None}
                if r.view.native is not None:seen.add(r.view.native)
                label=None
                if len(seen)==1:
                    tag=next(iter(seen)); old=[v for v in independent if v.native==tag]
                    if old and (r.view.native==tag or any(_different(v.pose,w.pose) for v in old for w in old)):
                        slot=(names.index(tag)+1 if tag in names else
                              0 if names or not tag.isdecimal() else int(tag))
                        spatial=(raw==slot) if slot else None
                        if spatial is None or np.count_nonzero(r.mask&spatial)>=.78*np.count_nonzero(spatial):
                            label=tag
                elif not seen and np.count_nonzero(raw[r.mask]>0)<=.03*r.area:
                    if _contested_surface(r,raw,z,k):contested+=1
                    else:label=tr.name
                if label is not None:
                    y,x=np.nonzero(r.mask)
                    xyz=_world(x,y,z[y,x],k,pose)
                    ok=np.logical_or.reduce([v.contains(xyz) for v in valid])
                    # Incompatible tentative measurements cannot corroborate
                    # the extent of this object, even on sites we never paint.
                    for code in np.unique(raw[y,x][raw[y,x]<-1]):
                        slot=-int(code)-1
                        tag=names[slot-1] if names else str(slot)
                        if tag!=label and (label!=tr.name or (raw==slot).any()):ok &= raw[y,x]!=code
                    # The native mapper owns ALL of its commitments, including
                    # tentative IDs. This observer is allowed to supply missing
                    # measurements, never to promote or replace existing ones.
                    if ok.sum()>=max(7,.42*r.area):
                        mask=np.zeros(raw.shape,bool);mask[y[ok],x[ok]]=True
                        mask &= (raw==0)|(raw==-1)
                        if mask.any():claims.append((label,mask))
            if len(tr.views)<3 and all(_different(r.view.pose,v.pose) for v in tr.views):
                tr.views.append(r.view)
        out=raw; palette=list(names)
        if claims:
            if not palette:palette=[str(n) for n in range(1,max_slot+1)]
            lookup={name:i+1 for i,name in enumerate(palette)}; proposed=np.zeros(raw.shape,np.int32)
            # Multiple disjoint envelopes asking for the same native ID in a
            # frame are competing explanations, even if they don't overlap.
            counts={}
            for label,_ in claims:counts[label]=counts.get(label,0)+1
            for label,mask in claims:
                if counts[label]>1:continue
                if label not in lookup:palette.append(label);lookup[label]=len(palette)
                proposed[mask]=np.where(proposed[mask]==0,lookup[label],-1)
            sites=proposed>0
            if sites.any():
                out=raw.astype(np.int32,copy=True);out[sites]=proposed[sites]
            else:palette=list(names)
        self.diagnostics=dict(regions=len(regs),tracks=len(self.tracks),matched=matches,rivals=ambiguous,
                              contested_new_objects=contested,recovered_sites=int(np.count_nonzero(raw!=out)))
        return out,tuple(palette)
