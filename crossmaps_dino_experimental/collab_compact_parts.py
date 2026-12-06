"""Source-local compact foreground patches, not a semantic class detector.

Connected camera-colour and axial-depth regions are only proposals. Require
metric foreground relief, tight same-source associations across captures and a
real DINO descriptor. Never seed an ID from estimated shared poses, a
peer's identity, simulator annotations or the rectangle surrounding a mask.
"""
import math

import cv2
import numpy as np

from collab_mask_tracks import _Patch, _score, _seeds, _known_owner
from collab_part_appearance import capture_dino
from collab_geometry import voxel_sample
from collab_contact_regions import candidates as contact_silhouettes


def compact_support(points):
    """Keep small-object interiors at measured scale, still <=96 original samples."""
    return voxel_sample(points,size=.018,limit=96)[0]

def regions(bgr,depth,K,existing,limit=24,*,min_contact_span=.07):
    """Return disjoint, measured candidate interiors at bounded resolution."""
    h,w=depth.shape; step=max(2,math.ceil(max(w/320,h/192)))
    z=np.ascontiguousarray(depth[::step,::step],np.float32)
    valid=np.isfinite(z)&(z>.18)&(z<7.)
    zz=np.where(valid,z,0.).astype(np.float32)
    lab=cv2.cvtColor(cv2.GaussianBlur(np.ascontiguousarray(bgr[::step,::step]),(3,3),.55),cv2.COLOR_BGR2LAB)
    f=lab.astype(np.float32);gh,gw=z.shape
    ch=np.linalg.norm(f[:,:-1]-f[:,1:],axis=2)
    cv=np.linalg.norm(f[:-1]-f[1:],axis=2)
    def edges(a,b):
        return valid[a]&valid[b]&(np.abs(zz[a]-zz[b])<.018+.012*np.minimum(zz[a],zz[b]))
    eh=edges(np.s_[:,:-1],np.s_[:,1:]);ev=edges(np.s_[:-1,:],np.s_[1:,:])
    kernel=np.ones((3,3),np.uint8);rim_far=cv2.dilate(zz,np.ones((5,5),np.uint8))>zz+.045
    seeds=_seeds(existing,K,z,step);options=[]
    for color in (16.,28.):
        lattice=np.zeros((2*gh-1,2*gw-1),np.uint8);lattice[::2,::2]=valid
        lattice[::2,1::2]=eh&(ch<color);lattice[1::2,::2]=ev&(cv<color)
        _,full,stats,_=cv2.connectedComponentsWithStats(lattice,connectivity=4)
        lbl=full[::2,::2];counts=np.bincount(lbl.ravel(),minlength=len(stats))
        eligible=np.flatnonzero((counts>=16)&(counts<.04*zz.size));eligible=eligible[eligible!=0]
        for i in eligible[np.argsort(-counts[eligible],kind='stable')[:192]]:
            x,y,ww,hh=stats[i,:4];u,v=(x+ww+1)//2,(y+hh+1)//2;x,y=(x+1)//2,(y+1)//2
            if min(u-x,v-y)<3:continue
            # A region cut by the camera border has no observed silhouette.
            if min(x,y,gw-u,gh-v)<1:continue
            m=lbl[y:v,x:u]==i; fill=m.mean()
            if fill<.52:continue
            rim=m&~cv2.erode(m.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            hits=rim&rim_far[y:v,x:u];boundary=hits.sum()/max(1,rim.sum())
            if boundary<.15 or hits.sum()<5:continue
            ys,xs=np.where(m);yu,xu=ys+y,xs+x;d=z[yu,xu]
            xyz=np.column_stack(((xu*step-K[0,2])*d/K[0,0],(yu*step-K[1,2])*d/K[1,1],d))
            span=np.linalg.norm(np.ptp(np.quantile(xyz,[.03,.97],axis=0),axis=0))
            if not .07<=span<=.68:continue
            rank=.38*min(1,boundary/.50)+.32*fill+.20*min(1,len(d)/75)+.10*min(1,span/.10)
            sel=np.linspace(0,len(d)-1,min(128,len(d)),dtype=int)
            options.append((rank,x,y,u,v,m,np.ascontiguousarray(xyz[sel],np.float32),float(span),np.median(lab[yu,xu],axis=0)))
    covered=np.zeros((gh,gw),bool);out=[]
    for rank,x,y,u,v,m,p,span,color in sorted(options,key=lambda x:(-x[0],x[2],x[1])):
        if np.count_nonzero(m&covered[y:v,x:u])>.18*m.sum():continue
        pix=np.zeros((gh,gw),bool);pix[y:v,x:u]=m
        if _known_owner(pix,seeds):continue
        covered|=pix;out.append((pix,step,p,span,color,rank))
        if len(out)>=limit:break
    # The narrow compact interiors get first choice. Fill only unclaimed space
    # from alternate depth/color cuts. This preserves incumbent source masks
    # and does not increase the proposal, point, DINO or identity budgets.
    if len(out)<limit:
        raw_lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB)
        for flat in contact_silhouettes(bgr,depth,step):
            if covered.ravel()[flat].mean()>.18:continue
            y,x=np.divmod(flat,gw)
            if min(x.min(),y.min(),gw-x.max()-1,gh-y.max()-1)<1:continue
            d=z[y,x];p=np.column_stack(((x*step-K[0,2])*d/K[0,0],(y*step-K[1,2])*d/K[1,1],d))
            span=np.linalg.norm(np.ptp(np.quantile(p,[.03,.97],axis=0),axis=0))
            if not min_contact_span<=span<=.68:continue
            pix=np.zeros(z.shape,bool);pix[y,x]=1
            if _known_owner(pix,seeds):continue
            covered|=pix;sel=np.linspace(0,len(p)-1,min(128,len(p)),dtype=int)
            out.append((pix,step,np.ascontiguousarray(p[sel],np.float32),float(span),np.median(raw_lab[y,x],axis=0),.72))
            if len(out)>=limit:break
    return out


class CompactPartTracks:
    """Bounded, two-capture tracks. Retired IDs are not reused within a session."""
    def __init__(self,max_tracks=128,limit=24,*,small_continuation=False):
        if type(max_tracks)!=int or type(limit)!=int or not 1<=max_tracks<=192 or not 1<=limit<=32:
            raise ValueError('Invalid compact part budget')
        self.tracks={};self.next_id=0;self.last=None;self.pose=None
        self.limit=limit;self.capacity=max_tracks
        self.small_continuation=small_continuation

    def _agreement(self,k,p):
        orig,last,*_=self.tracks[k]
        return min(_score(orig,p),_score(last,p))

    def observe(self,*,stamp_ns,bgr,depth,K,T_local_camera,dense,existing_surfaces):
        if self.last is not None and stamp_ns<=self.last:return [],[]
        if dense is None or depth.ndim!=2 or depth.size>2073600 or min(depth.shape)<16 or bgr.shape!=(*depth.shape,3) or bgr.dtype!=np.uint8:return [],[]
        if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:return [],[]
        if T_local_camera.shape!=(4,4) or not np.isfinite(T_local_camera).all():return [],[]
        if self.last is not None and (stamp_ns-self.last>30e9 or np.linalg.norm(T_local_camera[:3,3]-self.pose[:3,3])>2. or T_local_camera[:3,2]@self.pose[:3,2]<.12):
            self.tracks.clear()
        self.last=stamp_ns;self.pose=T_local_camera.copy()
        self.tracks={i:t for i,t in self.tracks.items() if stamp_ns-t[2]<=30e9}
        patches=[]
        proposals=regions(bgr,depth,K,existing_surfaces,self.limit)
        if self.small_continuation and self.tracks and len(proposals)<self.limit:
            for row in regions(bgr,depth,K,existing_surfaces,self.limit,min_contact_span=.05):
                if row[3]>=.07 or any(np.any(row[0]&r[0]) for r in proposals):continue
                proposals.append(row)
                if len(proposals)>=self.limit:break
        for pix,step,xyz,span,color,quality in proposals:
            d=capture_dino(dense,xyz,K)
            if d is None:continue
            p=np.ascontiguousarray(xyz@T_local_camera[:3,:3].T+T_local_camera[:3,3],np.float32)
            patches.append((_Patch(xyz,p,np.median(p,axis=0),span,d,None,color,quality),pix,step))
        old=list(self.tracks);sim=np.zeros((len(patches),len(old)))
        for i,(p,_,_) in enumerate(patches):
            for j,k in enumerate(old):
                sim[i,j]=self._agreement(k,p)
        surfaces=[];overlays=[];pixel_ok=None
        for i,(p,pix,step) in enumerate(patches):
            j=sim[i].argmax() if old else None;best=sim[i,j] if old else 0.
            if best<.55:
                if p.radius<.07:continue  # partial views can never start a track
                if len(self.tracks)<self.capacity:
                    self.next_id+=1;self.tracks[self.next_id]=(p,p,stamp_ns,stamp_ns)
                continue
            if best<(.80 if p.radius<.07 else .72):continue
            rivals=[0.,*np.delete(sim[i],j),*np.delete(sim[:,j],i)]
            if best-max(rivals)<.06:continue
            k=old[j];orig,_,_,first=self.tracks[k];self.tracks[k]=(orig,p,stamp_ns,first)
            if stamp_ns-first<2e8:continue
            # Expand only measured colour/depth-compatible pixels; never fill
            # the bounding box or bridge a depth hole at the source boundary.
            h,w=depth.shape
            m=pix.repeat(step,0).repeat(step,1)[:h,:w]
            if pixel_ok is None:
                z=depth[::step,::step].repeat(step,0).repeat(step,1)[:h,:w]
                own=bgr[::step,::step].repeat(step,0).repeat(step,1)[:h,:w]
                pixel_ok=np.isfinite(depth)&(np.abs(depth-z)<.03+.012*z)&(np.max(cv2.absdiff(bgr,own),axis=2)<35)
            m&=pixel_ok
            eid='mask:part:'+str(k)
            surfaces.append(dict(local_id='maskseg:part:'+str(k),entity_id=eid,points_camera=p.xyz,
                                 dino=p.dino,clip=None,quality=float(p.q),
                                 support_points=int(m.sum()),observation_support='current_mask_depth'))
            overlays.append((eid,m))
        return surfaces,overlays
