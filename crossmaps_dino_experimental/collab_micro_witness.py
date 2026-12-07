"""Experimental, bounded object evidence independent of pose-keyframe cadence.

Shadow claims only. Source IDs remain scoped to a session; confirmed alignment
must be supplied separately at read time. Never use a claim to update that pose.
"""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np


@dataclass(frozen=True)
class View:
    submap: str
    seq: int
    stamp: int
    mount: np.ndarray         # submap-from-camera
    local_pose: np.ndarray    # for same-source independence; never compare across robots
    xyz: np.ndarray           # actual currently depth-tested camera samples
    feature: np.ndarray


def independent(left,right):
    a,b=left.local_pose,right.local_pose
    angle=np.arccos(np.clip((np.trace(a[:3,:3].T @ b[:3,:3])-1)/2,-1,1))
    return (abs(left.stamp-right.stamp)>=250_000_000 and
            (np.linalg.norm(a[:3,3]-b[:3,3])>=.05 or angle>=math.radians(4)))


def packet(row,frame,submap,mount):
    # Native mapped points can include historic geometry. Only admit a sample
    # that the current calibrated depth camera actually measures at this range.
    xyz=np.asarray(row.get('points_camera',[]));d=row.get('capture_dino')
    if d is None:d=row.get('dino')
    if d is None or row.get('quality',0)<.30 or xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<10:return None
    d=np.asarray(d,np.float32)
    if d.ndim!=1 or not 1<=d.size<=1024 or not np.isfinite(d).all() or np.linalg.norm(d)<1e-5:return None
    xyz=xyz[np.isfinite(xyz).all(axis=1)&(xyz[:,2]>.12)]
    if len(xyz)>192:xyz=xyz[np.linspace(0,len(xyz)-1,192,dtype=int)]
    z=frame['depth'];K=frame['K']
    uv=np.rint(xyz[:,:2]/xyz[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
    ok=((uv>=0)&(uv<z.shape[::-1])).all(axis=1);x,y=uv[ok].T
    xyz=xyz[ok];good=np.abs(z[y,x]-xyz[:,2]) < .017+.004*xyz[:,2];xyz=xyz[good]
    if len(xyz)<10:return None
    extent=np.linalg.norm(np.ptp(np.quantile(xyz,[.07,.93],axis=0),axis=0))
    if not .045<=extent<=.76:return None
    if len(xyz)>40:xyz=xyz[np.linspace(0,len(xyz)-1,40,dtype=int)]
    return View(submap,frame['seq'],frame['stamp_ns'],np.asarray(mount,np.float32).copy(),
                np.asarray(frame['T_local_camera'],np.float32).copy(),xyz.astype(np.float32),
                (d/np.linalg.norm(d)).astype(np.float16))


class MicroBank:
    """48 owners x 3 actual exposures per source, no raw camera images."""
    LIMIT=48
    def __init__(self):
        self.views={};self.seen={}

    def add(self,frame,submap,mount):
        if not frame.get('integration_allowed',True):return
        prefix=tuple(str(frame[k]) for k in ('robot_id','session_id','calibration_id','feature_space_id'))
        for key in list(self.views):
            if key[:4]!=prefix:self.views.pop(key);self.seen.pop(key)
        offers={}
        for row in frame.get('surfaces',[])[:256]:
            eid=row.get('entity_id')
            if eid is None or str(eid).startswith(('floor:','wall:')):continue
            key=(*prefix,str(eid));v=packet(row,frame,submap,mount)
            if v is not None and (key not in offers or len(v.xyz)>len(offers[key].xyz)):offers[key]=v
        # A newly fragmented ID cannot eject an independently supported one
        # solely because it comes later in this frame.
        for key,v in sorted(offers.items(),key=lambda x:(x[0] not in self.views,-len(x[1].xyz),x[0])):
            if key not in self.views and len(self.views)>=self.LIMIT:
                options=[k for k,vs in self.views.items() if k not in offers and len(vs)<2]
                if not options:continue
                bye=min(options,key=lambda k:(self.seen[k],k));self.views.pop(bye);self.seen.pop(bye)
            vs=self.views.setdefault(key,[]);self.seen[key]=v.stamp
            if any(w.stamp==v.stamp for w in vs):continue
            if vs and not all(independent(v,w) for w in vs):continue
            if len(vs)<3:vs.append(v)
            else:vs[-1]=v   # retain the first two independent witnesses; refresh the third

    def nbytes(self):
        return sum(v.xyz.nbytes+v.feature.nbytes+v.mount.nbytes+v.local_pose.nbytes
                   for vs in self.views.values() for v in vs)


def compare(a,b,transforms):
    """Mutually best rival-aware physical patch claims, recomputed from scratch.

    Return source pairs, not assigned global IDs. If alignment is revoked or
    a rival catches up, the caller gets an empty/reduced replacement claim set.
    """
    def project(bank):
        out={}
        for k,vs in bank.views.items():
            obs=[]
            for v in vs:
                if v.submap not in transforms:continue
                t=transforms[v.submap]@v.mount
                p=v.xyz@t[:3,:3].T+t[:3,3]
                obs.append((v,p,np.median(p,axis=0),v.feature.astype(np.float32)))
            if len(obs)>=2:out[k]=obs
        return out
    aa,bb=project(a),project(b);candidates={}
    for ka,va in aa.items():
        for kb,vb in bb.items():
            if ka[0]==kb[0] or ka[3]!=kb[3]:continue
            witnesses=[]
            for i,(l,p,x,d) in enumerate(va):
                for j,(r,q,y,e) in enumerate(vb):
                    if d.shape!=e.shape or np.linalg.norm(x-y)>.115:continue
                    sim=float(d@e)
                    if sim<.84:continue
                    sq=((p[:,None,:]-q[None,:,:])**2).sum(axis=2)
                    overlap=min((sq.min(axis=0)<.043**2).mean(),(sq.min(axis=1)<.043**2).mean())
                    if overlap>=.52:witnesses.append((i,j,.75*overlap+.25*min(sim,1.)))
            # Two independent views on EACH source, not a cartesian product
            # of the same view that merely generates several positive scores.
            rank=max((min(x[2],y[2]) for x,y in combinations(witnesses,2)
                      if x[0]!=y[0] and x[1]!=y[1]),default=0.)
            if rank:candidates[ka,kb]=float(rank)
    winners={}
    for pair,score in candidates.items():
        rival=max((v for k,v in candidates.items() if k!=pair and (k[0]==pair[0] or k[1]==pair[1])),default=0.)
        if score>=.70 and score-rival>=.075:winners[pair]=score
    return winners
