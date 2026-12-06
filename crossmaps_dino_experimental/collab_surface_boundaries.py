"""Conservative local ownership veto based only on registered, single-camera RGB-D.

Keep the native identity of a well-supported primary surface. Do not attribute
a second, spatially separated silhouette to it merely because a source segment
contained samples of both. Vetoes are scoped to one source, owner and capture;
they are neither new object identities nor an edit to historical map points.
"""
from dataclasses import replace
import math

import cv2
import numpy as np


def _regions(z,lab):
    h,w=z.shape;valid=np.isfinite(z)&(z>.15)&(z<9.)
    lattice=np.zeros((2*h-1,2*w-1),np.uint8)
    lattice[::2,::2]=valid
    def joined(a,b):
        return (valid[a]&valid[b]&(np.abs(z[a]-z[b]) < .012+.008*np.minimum(z[a],z[b])) &
                (np.linalg.norm(lab[a]-lab[b],axis=2)<12.))
    lattice[::2,1::2]=joined(np.s_[:,:-1],np.s_[:,1:])
    lattice[1::2,::2]=joined(np.s_[:-1,:],np.s_[1:,:])
    return cv2.connectedComponents(lattice,connectivity=4)[1][::2,::2].copy()


def refine_surface_support(bgr,depth,K,surfaces):
    """Return original or narrowed point samples, plus owner-specific preview vetoes.

    The second result is opaque: pass it to suppress_boundary_projection.
    Never fill a new point or transfer one to a neighboring entity. Memory and
    image work use a bounded grid; this runs before capture-time DINO pooling.
    """
    if (depth.ndim!=2 or not 0<depth.size<=2_073_600 or bgr.shape!=(*depth.shape,3)
            or min(depth.shape)<32 or bgr.dtype!=np.uint8 or K.shape!=(3,3)
            or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not surfaces):
        return surfaces,None
    h,w=depth.shape; step=max(2,math.ceil(max(w/256,h/160)))
    z=np.ascontiguousarray(depth[::step,::step],np.float32)
    lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB).astype(np.float32)
    labels=_regions(z,lab);nr=int(labels.max())+1
    sizes=np.bincount(labels.ravel(),minlength=nr)
    cache={};forbidden={};result=[]
    def info(k):
        if k not in cache:
            iy,ix=np.nonzero(labels==k); y=slice(iy.min(),iy.max()+1);x=slice(ix.min(),ix.max()+1)
            # Physical occlusion against *another* measured color region. Paint
            # on a continuous wall alone can't veto part of the owner's support.
            yp=slice(max(0,y.start-2),min(z.shape[0],y.stop+2));xp=slice(max(0,x.start-2),min(z.shape[1],x.stop+2))
            p=labels[yp,xp]==k;dz=z[yp,xp]
            kern=np.ones((3,3),np.uint8)
            rim=p & ~cv2.erode(p.astype(np.uint8),kern,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            outer=cv2.dilate(np.where(~p&np.isfinite(dz),dz,0.).astype(np.float32),kern)
            edge=rim & (outer>dz+.035+.008*dz)
            cache[k]=(np.median(lab[iy,ix],axis=0),np.count_nonzero(edge)/max(1,rim.sum()),
                      (x.stop-x.start,y.stop-y.start))
        return cache[k]
    for s in surfaces:
        result.append(s)
        eid=s.get('entity_id');p=np.asarray(s.get('points_camera',[]))
        if (eid is None or str(eid).startswith(('mask:','floor:')) or p.ndim!=2 or
                p.shape[1]!=3 or not 20<=len(p)<=8192):continue
        ok=np.isfinite(p).all(1)&(p[:,2]>.15);uv=np.zeros((len(p),2),np.int32)
        uv[ok]=np.rint((p[ok,:2]/p[ok,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step).astype(int)
        ok&=((uv>=0)&(uv<z.shape[::-1])).all(1)
        x,y=np.clip(uv,(0,0),np.array(z.shape[::-1])-1).T
        ok&=np.abs(z[y,x]-p[:,2]) < .02+.006*p[:,2]
        ids=labels[y,x];cnt=np.bincount(ids[ok],minlength=nr);cnt[0]=0
        main=int(cnt.argmax());hits=cnt[main]
        if hits<12 or hits<.52*len(p) or sizes[main]>.26*z.size:continue
        core=p[ok&(ids==main)]
        # Test in the main face's 3-D frame: absolute depth alone confuses
        # slanted tabletops and walls. Only a coherent face can define a gap.
        center=np.median(core,axis=0);q=core-center
        axes=np.linalg.eigh(q.T@q)[1]
        if np.quantile(np.abs(q@axes[:,0]),.85)>.025 or np.ptp(q@axes[:,1])<.055:continue
        base_color,_,_=info(main)
        rejected=[]
        for rid in np.flatnonzero((cnt>=2)&(cnt<=.40*len(p))&(sizes>=10)&(sizes<.15*z.size)):
            if rid==main:continue
            col,edge,wh=info(int(rid))
            if min(wh)<3 or edge<.09 or np.linalg.norm(col-base_color)<8.:continue
            pts=p[ok&(ids==rid)]
            dist=(pts-center)@axes[:,0]
            if abs(np.median(dist))<.045 or np.mean(np.abs(dist)>.033)<.80:continue
            rejected.append(int(rid))
        if rejected:
            remove=ok&np.isin(ids,rejected)
            result[-1]=dict(s,points_camera=p[~remove].copy())
            forbidden.setdefault(str(eid),set()).update(rejected)
    return result,(step,labels,forbidden,depth) if forbidden else None


def suppress_boundary_projection(frame, veto):
    """A boundary veto may unassign only this capture's actual native owner."""
    if frame is None or not veto:return frame
    step,labels,forbidden,depth=veto
    # Production frames at or below MAX_PIXELS retain the registered RGB grid.
    h,w=frame.owners.shape
    if (h,w)!=depth.shape:return frame
    out=frame.owners.copy()
    y=np.minimum(np.rint(np.arange(h)/step).astype(int),labels.shape[0]-1)
    x=np.minimum(np.rint(np.arange(w)/step).astype(int),labels.shape[1]-1)
    labels_native=labels[y[:,None],x]
    visible=np.isfinite(depth)&(np.abs(depth[y[:,None]*step,x*step]-depth)<.02+.006*depth)
    for eid,regions in forbidden.items():
        if frame.local_ids:
            if eid not in frame.local_ids:continue
            slot=frame.local_ids.index(eid)+1
        else:
            if not eid.isdecimal():continue
            slot=int(eid)
        mask=np.isin(labels_native,list(regions)) & visible
        out[mask&((out==slot)|(out==-slot-1))]=-1
    return replace(frame,owners=np.frombuffer(out.tobytes(),out.dtype).reshape(out.shape))


class CaptureBoundaryGuard:
    """Apply the same measured boundary decision BEFORE local segment fusion.

    Build the grid once, using the ordinary 512 observation / 180 retained
    point sampling policy. Then veto all assigned points in just those regions,
    not just the samples exported to the collaborative backend.
    """
    def __init__(self,bgr,depth,K,points,uu,vv):
        self.bgr,self.depth,self.K=bgr,depth,K
        self.points,self.uu,self.vv=points,uu,vv
        self.veto=None;self._pixel_regions=None

    def prepare(self,groups):
        from collab_part_appearance import retained_support
        surfaces=[]
        for sid,group in groups.items():
            if not group["point_chunks"]:continue
            ii=np.unique(np.concatenate(group["point_chunks"]))
            if not len(ii):continue
            take=ii[np.linspace(0,len(ii)-1,min(512,len(ii)),dtype=int)]
            # At this stage use the proposed SEGMENT namespace. A new segment
            # doesn't need to have an entity yet to avoid fusing a neighbor.
            surfaces.append(dict(local_id=str(sid),entity_id=str(sid),points_camera=retained_support(self.points[take])))
        _,self.veto=refine_surface_support(self.bgr,self.depth,self.K,surfaces)
        if self.veto:
            step,regions,_,depth=self.veto
            x,y=np.rint(np.asarray(self.uu)/step).astype(int),np.rint(np.asarray(self.vv)/step).astype(int)
            np.clip(x,0,regions.shape[1]-1,out=x);np.clip(y,0,regions.shape[0]-1,out=y)
            z=self.points[:,2]
            self._pixel_regions=np.where(np.abs(depth[y*step,x*step]-z)<.02+.006*z,regions[y,x],0)

    def excluded(self,sid,ii):
        blocked=self.veto[2].get(str(sid)) if self.veto else None
        return np.isin(self._pixel_regions[ii],list(blocked)) if blocked else None

    def projection_veto(self,node):
        if not self.veto:return None
        step,labels,by_sid,depth=self.veto
        by_owner={}
        for sid,regions in by_sid.items():
            eid=node._effective_entity_id(node.entity_memory.segment_entity.get(int(sid)))
            if eid is not None:by_owner.setdefault(str(eid),set()).update(regions)
        return (step,labels,by_owner,depth) if by_owner else None
