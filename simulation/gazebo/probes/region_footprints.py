"""Experimental footprint counterfactual. NOT an active mapper policy.

Camera-space only. Source segment IDs come from measured, directly assigned
pixels, never from an image bounding box, a stored display ID or ground truth.
Candidate footprints are additional evidence, not local identity assignments.
"""
import cv2
import numpy as np


def _partition(valid, lab, depth):
    """Explicit four-connectivity on a registered sampling lattice."""
    h, w = valid.shape
    edges = np.zeros((2*h-1, 2*w-1), np.uint8)
    edges[::2, ::2] = valid
    def adjacency(a, b):
        dz = np.abs(depth[a]-depth[b])
        color = np.linalg.norm(lab[a]-lab[b], axis=2)
        return valid[a] & valid[b] & (dz < .028*np.maximum(.5, np.minimum(depth[a],depth[b]))) & (color < 22.)
    edges[::2,1::2] = adjacency(np.s_[:, :-1], np.s_[:, 1:])
    edges[1::2,::2] = adjacency(np.s_[:-1, :], np.s_[1:, :])
    return cv2.connectedComponents(edges, connectivity=4)[1][::2,::2]


def region_footprints(frame):
    """Return direct segment id -> measured camera XYZ, for one immutable capture.

    Does not write to frame, spend disk space, move point samples or extrapolate
    across unobserved depths. Empty return is expected for low-coverage views.
    """
    bgr, depth, K = (np.asarray(frame[k]) for k in ('rgb','depth','K'))
    if (depth.ndim!=2 or bgr.shape!=(*depth.shape,3) or bgr.dtype!=np.uint8 or K.shape!=(3,3)
        or not np.isfinite(K).all() or min(K[0,0], K[1,1])<=0 or not depth.size):
        return {}
    step=max(4, int(np.ceil(max(depth.shape)/240.)))
    z=np.ascontiguousarray(depth[::step,::step],np.float32)
    valid=np.isfinite(z)&(z>.12)&(z<10.)
    if not np.any(valid):return {}
    h,w=z.shape
    color=cv2.GaussianBlur(bgr,(5,5),1.2)[::step,::step]
    lab=cv2.cvtColor(np.ascontiguousarray(color),cv2.COLOR_BGR2LAB).astype(np.float32)
    regions=_partition(valid,lab,np.where(valid,z,0.))
    n=int(regions.max())+1
    sizes=np.bincount(regions.ravel(),minlength=n)
    seeds=[]; ids=[]
    for s in frame['surfaces']:
        p=np.asarray(s.get('points_camera',[]))
        if p.ndim!=2 or p.shape[1]!=3:continue
        p=p[np.isfinite(p).all(1)&(p[:,2]>.12)]
        if not len(p):continue
        uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step).astype(int)
        good=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        x,y=uv[good].T; zz=p[good,2]
        good=valid[y,x] & (np.abs(z[y,x]-zz)<.02+.005*zz)
        ip=np.unique(y[good]*w+x[good])
        if len(ip):
            ids.append((str(s['local_id']),s.get('entity_id'),s.get('quality',0)))
            seeds.append(ip)
    if not seeds:return {}
    # A different or unassigned segment can veto attribution even if it has
    # no useful embedding/quality. Multiple source segments are not pooled.
    votes=np.stack([np.bincount(regions.ravel()[ip],minlength=n) for ip in seeds])
    total=votes.sum(0)
    owner=votes.argmax(0)
    obs={}
    for si,(sid,eid,q) in enumerate(ids):
        if eid is None or q<.30:continue
        tags=np.flatnonzero((owner==si)&(votes[si]>=5)&(votes[si]>=.9*total)&
                (votes[si]>=.20*len(seeds[si]))&(sizes>=18)&(sizes<.19*z.size))
        # Work per entity is independent of the count of other small regions.
        tags=sorted((int(t) for t in tags if t),key=lambda t:-votes[si,t])[:2]
        clouds=[]
        for tag in tags:
            y,x=np.nonzero(regions==tag)
            zz=z[y,x]
            pts=np.column_stack(((x*step-K[0,2])*zz/K[0,0], (y*step-K[1,2])*zz/K[1,1],zz))
            if np.linalg.norm(np.ptp(np.percentile(pts,[2,98],axis=0),axis=0))>1.8:continue
            inside=seeds[si][regions.ravel()[seeds[si]]==tag]
            by,bx=np.divmod(inside,w)
            # A contiguous same-color patch alone cannot extrapolate a tiny
            # seed cluster across the face of a neighbor or a long wall.
            if min((np.ptp(bx)+1)/(np.ptp(x)+1),(np.ptp(by)+1)/(np.ptp(y)+1))<.38:continue
            ix=np.unique(np.floor(pts/.02).astype(np.int32),axis=0,return_index=True)[1]
            if len(ix)>128:ix=ix[np.linspace(0,len(ix)-1,128,dtype=int)]
            if len(ix)>=6:clouds.append(pts[ix].astype(np.float32))
        if clouds:obs[sid]=np.vstack(clouds)
    return obs
