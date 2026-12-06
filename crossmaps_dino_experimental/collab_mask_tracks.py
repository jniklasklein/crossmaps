"""Bounded, source-local supplemental RGB-D mask tracks for unowned parts.

Only a current depth-verified silhouette can render an ID. Objects do not
inherit that ID by proximity, and neither Gazebo truth nor a peer's pose enters
this module. Call for accepted camera-to-local poses, one tracker per session.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np


def _unit(x):
    if x is None:return None
    a=np.asarray(x,dtype=np.float32)
    if a.ndim!=1 or not 0<len(a)<=2048 or not np.isfinite(a).all():return None
    n=np.linalg.norm(a)
    return a/n if n>1e-5 else None


def _depth_component(m,z):
    h,w=m.shape
    valid=m&np.isfinite(z)&(z>.12)&(z<8.)
    if valid.sum()<16:return None
    lattice=np.zeros((2*h-1,2*w-1),np.uint8);lattice[::2,::2]=valid
    def adjacency(a,b):
        return valid[a]&valid[b]&(np.abs(z[a]-z[b])<.04+.025*np.minimum(z[a],z[b]))
    lattice[::2,1::2]=adjacency(np.s_[:,:-1],np.s_[:,1:])
    lattice[1::2,::2]=adjacency(np.s_[:-1,:],np.s_[1:,:])
    labels=cv2.connectedComponents(lattice,connectivity=4)[1][::2,::2]
    counts=np.bincount(labels.ravel());counts[0]=0
    winner=np.argmax(counts)
    if counts[winner]<.78*valid.sum():return None
    return labels==winner


def _seeds(surfaces,K,z,step):
    h,w=z.shape;slots={}
    for s in surfaces:
        p=np.asarray(s.get('points_camera',[]))
        if p.ndim!=2 or p.shape[1]!=3:continue
        p=p[np.isfinite(p).all(1)&(p[:,2]>.1)]
        uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step).astype(int)
        ok=((uv>=0)&(uv<[w,h])).all(1)
        x,y=uv[ok].T;d=p[ok,2];visible=np.abs(z[y,x]-d)<.025+.006*d
        eid=s.get('entity_id') if s.get('quality',0)>=.3 else None
        slots.setdefault(eid,set()).update((y[visible]*w+x[visible]).tolist())
    return {k:np.asarray(sorted(v),int) for k,v in slots.items() if v}


def _known_owner(pix,seeds):
    if not seeds:return False
    counts=[(int(pix.ravel()[s].sum()),e,len(s)) for e,s in seeds.items()]
    count,eid,n=max(counts,key=lambda row:row[0])
    if eid is None or count<5 or count<.85*sum(c[0] for c in counts) or count<.52*n:return False
    y,x=np.nonzero(pix);hit=seeds[eid][pix.ravel()[seeds[eid]]];sy,sx=np.divmod(hit,pix.shape[1])
    return min((np.ptp(sx)+1)/(np.ptp(x)+1),(np.ptp(sy)+1)/(np.ptp(y)+1))>.38


@dataclass(eq=False)
class _Patch:
    xyz:np.ndarray
    p:np.ndarray
    mid:np.ndarray
    radius:float
    dino:np.ndarray
    clip:object
    color:np.ndarray
    q:float


def _score(a,b):
    if a.dino.shape!=b.dino.shape:return 0.
    sim=float(a.dino@b.dino)
    if sim<.78:return 0.
    if a.clip is not None and b.clip is not None and (a.clip.shape!=b.clip.shape or float(a.clip@b.clip)<.62):return 0.
    radius=np.clip(.028+.075*min(a.radius,b.radius),.035,.085)
    if np.linalg.norm(a.mid-b.mid)>.055+.52*max(a.radius,b.radius):return 0.
    color=float(np.linalg.norm((a.color-b.color)*[.6,1.,1.]))
    if color>37:return 0.
    da,db=[cv2.batchDistance(x,y,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0] for x,y in ((a.p,b.p),(b.p,a.p))]
    ca,cb=float(np.mean(da<radius**2)),float(np.mean(db<radius**2))
    if min(ca,cb)<.25 or max(ca,cb)<.58:return 0.
    return .34*sim+.24*min(ca,cb)+.20*max(ca,cb)+.13*math.exp(-.5*(color/18)**2)+.09*min(a.radius,b.radius)/max(a.radius,b.radius)


class SourceMaskTracks:
    def __init__(self,max_tracks=96,max_outputs=12):
        if not (type(max_tracks) is int and 1<=max_tracks<=256 and type(max_outputs) is int and 1<=max_outputs<=24):
            raise ValueError('Invalid supplemental mask-track capacity')
        self.max_tracks=max_tracks;self.max_outputs=max_outputs;self.tracks={};self.next_id=1
        self.last_stamp=None;self.last_pose=None

    def observe(self,*,stamp_ns,bgr,depth,K,T_local_camera,masks,dino,clip,quality,existing_surfaces):
        if self.last_stamp is not None and stamp_ns<=self.last_stamp:return [],[]
        h,w=depth.shape
        if (bgr.shape!=(h,w,3) or bgr.dtype!=np.uint8 or not 0<h*w<=2073600 or
                K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or
                T_local_camera.shape!=(4,4) or not np.isfinite(T_local_camera).all()):return [],[]
        if self.last_pose is not None:
            dt=(stamp_ns-self.last_stamp)*1e-9
            if (dt>30 or np.linalg.norm(T_local_camera[:3,3]-self.last_pose[:3,3])>min(2.0,.35+dt*1.6) or
                T_local_camera[:3,2]@self.last_pose[:3,2]<math.cos(math.radians(min(85.,15.+dt*120.)))):
                self.tracks.clear()  # do not reuse IDs after discontinuities
        self.last_stamp=stamp_ns;self.last_pose=T_local_camera.copy()
        self.tracks={i:t for i,t in self.tracks.items() if stamp_ns-t['stamp']<=30e9}
        step=max(2,math.ceil(max(w/240,h/144)))
        z=np.ascontiguousarray(depth[::step,::step],np.float32)
        lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB)
        zz=np.where(np.isfinite(z),z,0.); seeds=_seeds(existing_surfaces,K,z,step)
        captures=[]
        kernel=np.ones((3,3),np.uint8)
        # The local proposal stack prioritizes projected SAM masks followed by
        # bounded detail masks. Never let malformed input grow CPU without cap.
        for i,mask in enumerate(masks):
            if i>=128:break
            if (mask is None or mask.shape!=(h,w) or mask.dtype!=np.bool_ or i>=len(quality) or i>=len(dino)):continue
            if not np.isfinite(quality[i]) or not .30 <= quality[i] <= 1.:continue
            d=_unit(dino[i]);c=_unit(clip[i]) if clip is not None and i<len(clip) else None
            if d is None:continue
            raw=mask[::step,::step];n=int(raw.sum())
            if n<18 or n>.33*z.size:continue
            pix=_depth_component(raw,z)
            if pix is None or _known_owner(pix,seeds):continue
            y,x=np.nonzero(pix);dz=z[y,x]
            p=np.column_stack([(x*step-K[0,2])*dz/K[0,0],(y*step-K[1,2])*dz/K[1,1],dz])
            lo,hi=np.percentile(p,[3,97],axis=0);span=float(np.linalg.norm(hi-lo))
            if not .045<=span<=1.55 or min(np.ptp(x),np.ptp(y))<2:continue
            rim=pix&~cv2.erode(pix.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            farther=cv2.dilate(np.where(~pix,zz,0.),np.ones((5,5),np.uint8))>z+.045
            front=float((rim&farther).sum()/max(1,rim.sum()))
            if front<.15:continue
            # A ring on a wall or floor texture is not a separate object.
            which=np.linspace(0,len(x)-1,min(150,len(x)),dtype=int)
            xyz=np.ascontiguousarray(p[which],np.float32)
            local=np.ascontiguousarray(xyz@T_local_camera[:3,:3].T+T_local_camera[:3,3],np.float32)
            patch=_Patch(xyz,local,np.median(local,axis=0),span,d,c,np.median(lab[pix],axis=0),float(quality[i]))
            rank=.5*min(1.,front/.65)+.3*patch.q+.2*min(1.,len(x)/130.)
            captures.append((rank,pix,mask,patch))
        # Nested/alternative masks are different hypotheses, not additional
        # identities or corroboration. Distinct objects can touch at a rim.
        selected=[]
        for row in sorted(captures,key=lambda row:-row[0]):
            p=row[1]
            if any(np.count_nonzero(p&r[1])>.22*min(p.sum(),r[1].sum()) for r in selected):continue
            selected.append(row)
            if len(selected)>=self.max_outputs:break
        matrix=np.zeros((len(selected),len(self.tracks)))
        old=list(self.tracks)
        for i,(_,pix,_,p) in enumerate(selected):
            for j,tid in enumerate(old):
                tr=self.tracks[tid]
                # Both the first witness and last witness constrain a track;
                # many incremental partial overlaps must not walk into a neighbor.
                matrix[i,j]=min(_score(p,tr['first']),_score(p,tr['last']))
        surfaces=[];overlays=[]
        for i,(_,pix,mask,p) in enumerate(selected):
            j=int(np.argmax(matrix[i])) if old else None
            score=matrix[i,j] if old else 0.
            if score>=.70:
                rivals=[0.]+matrix[i,np.arange(len(old))!=j].tolist()+matrix[np.arange(len(selected))!=i,j].tolist()
                if score-max(rivals)<.045:continue  # ambiguous owner; no birth/overwrite
                tid=old[j];tr=self.tracks[tid]
                tr.update(last=p,stamp=stamp_ns)
            elif score>.54:continue
            else:
                if len(self.tracks)>=self.max_tracks:continue
                tid=self.next_id;self.next_id+=1
                self.tracks[tid]=dict(first=p,last=p,first_stamp=stamp_ns,stamp=stamp_ns)
                continue
            if stamp_ns-tr['first_stamp']<200_000_000:continue
            # Draw only native pixels actually supported by the segmented
            # axial depths. No bounding-box fill or interpolated sensor depths.
            reg=pix.repeat(step,0).repeat(step,1)[:h,:w]
            depth_at_grid=z.repeat(step,0).repeat(step,1)[:h,:w]
            support=reg&mask&np.isfinite(depth)&(np.abs(depth-depth_at_grid)<.035+.025*depth_at_grid)
            eid='mask:'+str(tid)
            overlays.append((eid,support))
            surfaces.append(dict(local_id='maskseg:'+str(tid),entity_id=eid,points_camera=p.xyz.copy(),
                                 dino=p.dino.copy(),clip=None if p.clip is None else p.clip.copy(),
                                 quality=p.q,support_points=int(support.sum()),observation_support='current_mask_depth'))
        return surfaces,overlays
