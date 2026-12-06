"""Rebuildable boundary estimate from *original* calibrated ownership measurements.

An optional estimator, not a writer of segment IDs. The caller supplies confirmed,
current, common-frame poses and a single membership dictionary for all captures.
Re-evaluate from source after a pose change, split or unlink. Never feed a result
back as an observation. No Gazebo/ground truth/scene categories are used.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class View:
    key: str
    rover: str
    pose: np.ndarray             # common frame <- optical frame
    K: np.ndarray                # intrinsics for this raster (origin 0)
    depth: np.ndarray            # metres, optical z
    rgb: np.ndarray
    native: np.ndarray           # >0 current canonical dictionary slot, 0 otherwise
    interior: np.ndarray         # eroded measured IDs; never vote from mask edges
    local_claim: np.ndarray      # explicit unlinked, non-tentative local measurement
    contested: np.ndarray        # measured overlapping masks or explicit source disagreement
    behind: np.ndarray           # depth through an opening in the same silhouette
    anchored: np.ndarray         # measured 3-D and color support, not just blanket mask ownership

    @classmethod
    def measured(cls, key, rover, pose, K, depth, rgb, native,local_claim=None,seeds=None,contested=None):
        dep=np.asarray(depth, np.float32); ids=np.asarray(native)
        pose=np.asarray(pose,np.float64); K=np.asarray(K,np.float64)
        rgb=np.asarray(rgb)
        if (dep.ndim!=2 or min(dep.shape,default=0)<3 or ids.shape!=dep.shape or
                ids.dtype.kind not in 'iu' or ids.min()<0 or ids.max()>32767 or
                rgb.shape!=(*dep.shape,3) or rgb.dtype!=np.uint8 or not key or not rover or
                K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or
                not np.allclose(K[2],[0,0,1]) or not np.isclose(K[1,0],0) or
                pose.shape!=(4,4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3],[0,0,0,1]) or
                not np.allclose(pose[:3,:3].T @ pose[:3,:3],np.eye(3),atol=1e-4) or
                np.linalg.det(pose[:3,:3])<0):
            raise ValueError("Invalid measured camera")
        local=np.zeros(dep.shape,bool) if local_claim is None else np.asarray(local_claim)
        contest=np.zeros(dep.shape,bool) if contested is None else np.asarray(contested)
        if any(m.shape!=dep.shape or m.dtype!=bool for m in (local,contest)):raise ValueError("Invalid local support")
        ids=ids.astype(np.int16)
        kernel=np.ones((3,3),np.uint8)
        core=np.where(cv2.erode(ids,kernel)==cv2.dilate(ids,kernel),ids,0)
        core[[0,-1],:]=0; core[:,[0,-1]]=0
        anchored=measured_support(dep,rgb,ids,K,seeds or {})
        arrays=(pose.copy(),K.copy(),dep.copy(),rgb.copy(),ids,core,local.copy(),contest.copy(),depth_opening(dep,ids,K),anchored)
        for a in arrays:a.flags.writeable=False
        return cls(key,rover,*arrays)


def measured_support(depth,rgb,ids,K,seeds):
    """Which mask pixels have nearby measured 3-D seeds for this owner?

    Use both spatial distance and appearance relative to a seed (not a chain
    of increasingly different pixels). A slat in front of a pot must not
    license ownership of the pot solely because they share a 2-D silhouette.
    """
    support=np.zeros(ids.shape,bool)
    for i,source in seeds.items():
        if i<=0:continue
        pts=np.asarray(source,dtype=np.float32)
        if pts.ndim!=2 or pts.shape[1]!=3:raise ValueError("Invalid optical surface samples")
        pts=pts[np.isfinite(pts).all(axis=1)&(pts[:,2]>.1)&(pts[:,2]<12)]
        yq,xq=np.nonzero((ids==i)&np.isfinite(depth)&(depth>.1)&(depth<12))
        if not len(pts) or not len(yq):continue
        x=np.rint((K[0,0]*pts[:,0]+K[0,1]*pts[:,1])/pts[:,2]+K[0,2]).astype(int)
        y=np.rint(K[1,1]*pts[:,1]/pts[:,2]+K[1,2]).astype(int)
        inside=(x>=0)&(y>=0)&(x<ids.shape[1])&(y<ids.shape[0])
        x,y,p=x[inside],y[inside],pts[inside]
        ok=(ids[y,x]==i)&(np.abs(depth[y,x]-p[:,2])<=.035)
        if not np.any(ok):continue
        color_scale=1/34.;dist_scale=1/.075
        seeds6=np.column_stack((p[ok]*dist_scale,rgb[y[ok],x[ok]]*color_scale)).astype(np.float32)
        z=depth[yq,xq]
        yn=(yq-K[1,2])/K[1,1]
        q=np.column_stack(((xq-K[0,2]-K[0,1]*yn)*z/K[0,0],yn*z,z))
        q6=np.column_stack((q*dist_scale,rgb[yq,xq]*color_scale)).astype(np.float32)
        # Exact OpenCV nearest neighbour; the ROS environment needs no SciPy.
        dist,_=cv2.batchDistance(q6,seeds6,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
        support[yq,xq]=dist[:,0]<1.
    return support


def depth_opening(z,ids,K):
    """Conservative cue that a 2-D mask spans a hole, not a solid 3-D face.

    Opposite gateposts must belong to this very same mask, agree in depth and
    BOTH occlude the centre by >=8 cm. Image borders never wrap or supply votes.
    Separate labels on either side cannot carve another object's surface.
    """
    out=np.zeros(z.shape,bool)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        focal=K[0,0] if not dy else K[1,1] if not dx else min(K[0,0],K[1,1])*.707
        for step in {max(1,int(round(focal*t))) for t in (.015,.035,.065)}:
            u=dx*step;v=dy*step
            if 2*abs(u)>=z.shape[1] or 2*abs(v)>=z.shape[0]:continue
            h,w=z.shape; y,x=abs(v),abs(u)
            mid=np.s_[y:h-y,x:w-x];a=np.s_[y+v:h-y+v,x+u:w-x+u];b=np.s_[y-v:h-y-v,x-u:w-x-u]
            with np.errstate(invalid='ignore'):
                out[mid]|=((ids[mid]>0)&(ids[a]==ids[mid])&(ids[b]==ids[mid])&
                    np.isfinite(z[mid])&(z[a]>.1)&(z[b]>.1)&(np.abs(z[a]-z[b])<.04)&
                    (z[mid]-np.maximum(z[a],z[b])>.08))
    return out


def distinct(a,b):
    """Viewpoint, not frame count or robot name, determines independence."""
    # Pure rotation around one optical center adds rays but no change of
    # viewpoint for a point that is visible in both images.
    return np.linalg.norm(a.pose[:3,3]-b.pose[:3,3])>=.12


def supported_gap(target,candidates):
    """A local outline is evidence too. Fill small holes, not its exterior.

    For an already visible ID require measured target pixels on opposite
    sides, at the same depth and appearance, in addition to the external
    witnesses. This is not interpolation: unsuitable donors never get here.
    """
    ids=target.native;K=target.K;z=target.depth;h,w=z.shape
    compatible=np.zeros(z.shape,bool)
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        focal=K[0,0] if not dy else K[1,1] if not dx else min(K[0,0],K[1,1])*.707
        for step in {max(1,int(round(focal*t))) for t in (.012,.035,.065)}:
            u=dx*step;v=dy*step;y,x=abs(v),abs(u)
            if 2*x>=w or 2*y>=h:continue
            m=np.s_[y:h-y,x:w-x];a=np.s_[y+v:h-y+v,x+u:w-x+u];b=np.s_[y-v:h-y-v,x-u:w-x-u]
            with np.errstate(invalid='ignore'):
                ok=(candidates[m]>0)&(ids[a]==candidates[m])&(ids[b]==candidates[m])&(
                    np.maximum(np.abs(z[a]-z[m]),np.abs(z[b]-z[m]))<.04)
            # Avoid an extra image-sized RGB temporary when the masks already disagree.
            yy,xx=np.nonzero(ok);yy+=y;xx+=x
            c=target.rgb[yy,xx].astype(np.int16)
            good=(np.max(np.abs(target.rgb[yy+v,xx+u]-c),axis=1)<=24)&(
                  np.max(np.abs(target.rgb[yy-v,xx-u]-c),axis=1)<=24)
            compatible[yy[good],xx[good]]=True
    return compatible.ravel()


def witnesses(target, sources, limit=16):
    """Bound comparisons; choose geometrically close, non-repeated viewpoints."""
    if not 0<limit<=32:raise ValueError("Invalid witness budget")
    def cost(s):
        return (np.linalg.norm(target.pose[:3,3]-s.pose[:3,3])+
                (1-np.dot(target.pose[:3,2],s.pose[:3,2])),s.key)
    selected=[]
    for s in sorted((s for s in sources if s.key!=target.key),key=cost):
        if cost(s)[0]>4.5:break
        if all(s.key!=v.key and distinct(s,v) for v in selected):
            selected.append(s)
            if len(selected)==limit:break
    return selected


def refine(target,sources,*,require_peer=False,min_views=2,guarded=True,require_anchors=True,
           preserve_outline=True):
    """Transfer an ID to *measured depth pixels*, never across unmeasured space.

    Each donor must contain the projected surface at the expected depth, have
    compatible color, and carry an unambiguous interior label there. Abstain if
    any eligible witness reports a competing positive ID. In the default arm,
    additions also need measured 3-D anchors in both donor views, and never
    overwrite confident local or canonical labels. The unguarded comparison
    permits a third view to displace an existing positive.
    """
    if not 2<=min_views<=8:raise ValueError("Invalid corroboration threshold")
    z=target.depth.ravel()
    iy,ix=np.indices(target.depth.shape,dtype=np.float32)
    yn=(iy.ravel()-target.K[1,2])/target.K[1,1]
    with np.errstate(invalid='ignore'):
        P=np.stack(((ix.ravel()-target.K[0,2]-target.K[0,1]*yn)*z/target.K[0,0],yn*z,z),axis=1).astype(np.float32)
    good=np.isfinite(P).all(axis=1)&(z>.1)&(z<12.)
    # Make subsequent matrix products well-defined even for depth holes.
    P[~good]=0
    color=target.rgb.reshape(-1,3).astype(np.int16)
    raw=target.native.ravel()
    first=np.zeros(z.size,np.int16); conflict=np.zeros(z.size,bool)
    votes=np.zeros(z.size,np.uint8);peer=np.zeros(z.size,bool)
    anchors=np.zeros(z.size,np.uint8)
    for view in witnesses(target,sources):
        rel=np.linalg.solve(view.pose,target.pose).astype(np.float32)
        xyz=P@rel[:3,:3].T+rel[:3,3]; d=xyz[:,2]
        # Check float coordinates before casting, including near z=0.
        valid=good&(d>.1)&(d<12.); div=np.where(valid,d,1)
        u=(view.K[0,0]*xyz[:,0]+view.K[0,1]*xyz[:,1])/div+view.K[0,2]
        v=view.K[1,1]*xyz[:,1]/div+view.K[1,2]
        h,w=view.depth.shape
        ii=np.flatnonzero(valid&(u>=0)&(u<=w-1)&(v>=0)&(v<=h-1))
        x=np.rint(u[ii]).astype(int);y=np.rint(v[ii]).astype(int)
        label=view.interior[y,x]
        # Visibility test is symmetric: reject foreground occluders and rays
        # ending behind the target. A distant same-colored wall is not a vote.
        ok=((label>0)&(np.abs(view.depth[y,x]-d[ii])<=np.minimum(.050,.020+.005*d[ii]))&
            (np.max(np.abs(view.rgb[y,x].astype(np.int16)-color[ii]),axis=1)<=24))
        ii=ii[ok];label=label[ok];anchored=view.anchored[y[ok],x[ok]]
        if guarded:
            through=view.behind[y[ok],x[ok]]
            ii=ii[~through];label=label[~through];anchored=anchored[~through]
        conflict[ii]|=(first[ii]!=0)&(first[ii]!=label)
        first[ii]=label;votes[ii]+=1;anchors[ii]+=anchored
        if view.rover!=target.rover:peer[ii[anchored] if require_anchors else ii]=True
    if guarded:
        # Do not paint over a distinct confident local or canonical observation.
        decide=(raw==0)&~target.local_claim.ravel()&~target.behind.ravel()
        decide&=~target.contested.ravel()
        if preserve_outline:
            visible=np.isin(first,np.unique(raw[raw>0]))
            new_object=(~visible)&(anchors>=3)
            decide&=new_object|supported_gap(target,first.reshape(target.depth.shape))
        baseline=raw
    else:
        decide=(raw==0)|(votes>=max(3,min_views));baseline=raw
    decide&=(~conflict)&(votes>=min_views)
    if require_anchors:decide&=anchors>=min_views
    if require_peer:decide&=peer
    return np.where(decide,first,baseline).astype(np.int16).reshape(target.depth.shape)
