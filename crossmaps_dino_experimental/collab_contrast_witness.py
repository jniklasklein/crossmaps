"""Revisable source-local witnesses for *separately observed* neighboring surfaces.

An RGB mask is a proposal, not a physical object. Spawn/recognize a pair only
when the camera measures a depth opening between its separated silhouettes.
Confirm it on another local viewpoint. The more ambiguous member cannot use
the other member's match as its own evidence. A failed view abstains rather
than rendering the previous mask. Only the normal shared backend may certify
a cross-rover identity. No tracker inference, global alignment or labels here.
"""
from dataclasses import dataclass
import math
import cv2
import numpy as np

from collab_part_appearance import capture_dino


@dataclass(eq=False)
class Region:
    center: np.ndarray
    points: np.ndarray         # measured, estimated *local* frame
    span: float
    descriptor: np.ndarray


@dataclass(eq=False)
class Track:
    anchor: Region
    last: Region
    pose: np.ndarray
    stamp: int
    rivals: set


def _parts(mask, depth):
    """Split a single proposal if its measured sites are depth disconnected."""
    m=mask & np.isfinite(depth) & (depth>.18) & (depth<7.)
    y,x=np.nonzero(m)
    if not 16<=len(y)<=depth.size*.20:return
    sl=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    m,z=m[sl],depth[sl];h,w=m.shape
    if min(h,w)<3:return
    grid=np.zeros((2*h-1,2*w-1),np.uint8); grid[::2,::2]=m
    for dst,a,b in [(np.s_[1::2,::2],np.s_[:-1],np.s_[1:]),(np.s_[::2,1::2],np.s_[:,:-1],np.s_[:,1:])]:
        grid[dst]=m[a]&m[b]&(np.abs(z[a]-z[b])<.025+.015*np.minimum(z[a],z[b]))
    labels=cv2.connectedComponents(grid,connectivity=4)[1][::2,::2]
    n=np.bincount(labels.ravel());n[0]=0
    for label in np.argsort(-n,kind='stable')[:3]:
        if n[label]<max(16,.05*len(y)):break
        out=np.zeros(depth.shape,bool);out[sl]=labels==label
        yield out


def _depth_gap(a,b,depth):
    """Require a measured back surface *between* the region interiors.

    An unmeasured gap, a texture edge in one plane, or projected boxes that
    happen to be close are not negative evidence.
    """
    ax,ay,az=a;bx,by,bz=b
    n=int(max(abs(ax-bx),abs(ay-by)))+1
    if not 4<=n<=100:return False
    t=np.linspace(0,1,n)
    d=depth[np.rint(ay+t*(by-ay)).astype(int),np.rint(ax+t*(bx-ax)).astype(int)]
    open_sites=np.isfinite(d)&(d>.05+az+t*(bz-az))&(t>.08)&(t<.92)
    return bool((open_sites[1:]&open_sites[:-1]).any())


def _regions(depth,K,pose,masks,dense,step):
    """Small proposal interiors only; no color classes or Gazebo assumptions."""
    z=np.ascontiguousarray(depth[::step,::step],np.float32)
    ker=np.ones((3,3),np.uint8)
    zz=np.where(np.isfinite(z),z,0.)
    exterior=cv2.dilate(zz,np.ones((5,5),np.uint8))
    candidates=[]
    for i,raw in enumerate(masks):
        if i>=96:break
        if not isinstance(raw,np.ndarray) or raw.dtype!=bool or raw.shape!=z.shape:continue
        for pix in _parts(raw,z):
            y,x=np.nonzero(pix); dz=z[y,x]
            if min(np.ptp(x),np.ptp(y))<2:continue
            # A clipped object can support recognition later, but is a poor
            # source for a new distinctness claim; conservatively omit here.
            if min(x.min(),y.min(),z.shape[1]-1-x.max(),z.shape[0]-1-y.max())<1:continue
            xyz=np.column_stack(((x*step-K[0,2])*dz/K[0,0],(y*step-K[1,2])*dz/K[1,1],dz)).astype(np.float32)
            span=float(np.linalg.norm(np.ptp(np.percentile(xyz,[5,95],axis=0),axis=0)))
            if not .045<=span<=.75:continue
            rim=pix&~cv2.erode(pix.astype(np.uint8),ker).astype(bool)
            silhouette=float(np.mean(exterior[rim]>z[rim]+.045))
            if silhouette<.15:continue
            which=np.linspace(0,len(x)-1,min(96,len(x)),dtype=int); xyz=xyz[which]
            # The median is not always on the silhouette. Anchor the gap ray
            # on a real interior measurement, not an imaginary box center.
            cx,cy=np.median(x),np.median(y)
            k=np.argmin((x-cx)**2+(y-cy)**2)
            rank=min(.8,silhouette)+.18*min(1.,len(x)/96)
            candidates.append((rank,pix,xyz,span,(int(x[k]),int(y[k]),float(dz[k]))))
    selected=[]
    for rank,pix,xyz,span,uv in sorted(candidates,key=lambda v:-v[0]):
        if any(np.sum(pix&q[1])>.20*min(int(pix.sum()),int(q[1].sum())) for q in selected):continue
        d=capture_dino(dense,xyz,K)
        if d is None:continue
        p=np.ascontiguousarray(xyz@pose[:3,:3].T+pose[:3,3],np.float32)
        selected.append((rank,pix,xyz,uv,Region(np.median(p,axis=0),p,span,d)))
        if len(selected)>=12:break
    return selected,z


def _score(a,b):
    scale=min(a.span,b.span)
    if np.linalg.norm(a.center-b.center)>.045+.32*scale or scale<.49*max(a.span,b.span):return 0.
    if a.descriptor.shape!=b.descriptor.shape:return 0.
    app=float(a.descriptor@b.descriptor)
    if app<.74:return 0.
    radius=np.clip(.022+.065*scale,.029,.052)
    hit=[]
    for p,q in ((a.points,b.points),(b.points,a.points)):
        d=cv2.batchDistance(p,q,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0].ravel()
        hit.append(float(np.mean(d<radius**2)))
    if min(hit)<.28 or max(hit)<.54:return 0.
    return .35*app+.45*min(hit)+.20*max(hit)


class ContrastWitnesses:
    """No ID recycling. Missing/merged views cannot emit or strengthen an ID."""
    def __init__(self,*,joint_history=True,measured_recall=False):
        self.tracks={};self.serial=0;self.stamp=None;self.pose=None;self.calibration=None
        self.joint_history=joint_history  # False is a replay-only mechanism ablation.
        self.recall=None
        if measured_recall:
            if not joint_history:raise ValueError('Measured recall requires certified two-view neighboring surfaces')
            from collab_measured_recall import MeasuredRecall
            self.recall=MeasuredRecall()
        self.diagnostics={}

    def reset_continuity(self):
        self.tracks.clear()
        if self.recall is not None:self.recall.clear()

    def observe(self,*,stamp,depth,K,pose,masks,dense,step,calibration):
        if self.stamp is not None and stamp<=self.stamp:return [],[]
        if (depth.ndim!=2 or depth.size>2073600 or K.shape!=(3,3) or pose.shape!=(4,4)
                or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.isfinite(pose).all()
                or not 1<=step<=16):return [],[]
        if self.stamp is not None:
            if (self.calibration!=calibration or np.linalg.norm(self.pose[:3,3]-pose[:3,3])>.65
                    or self.pose[:3,2]@pose[:3,2]<.65):
                self.reset_continuity()
            elif stamp-self.stamp>2.5e9:
                self.tracks.clear()
        self.stamp,self.pose,self.calibration=stamp,pose.copy(),calibration
        self.tracks={k:v for k,v in self.tracks.items() if stamp-v.stamp<=5e9}
        alive=self.tracks.keys()
        for tr in self.tracks.values():tr.rivals.intersection_update(alive)
        rows,z=_regions(depth,K,pose,masks,dense,step)
        edges=set()
        for i,(_,a,_,pa,ra) in enumerate(rows):
            for j,(_,b,_,pb,rb) in enumerate(rows[:i]):
                delta=float(np.linalg.norm(ra.center-rb.center))
                if not .38*min(ra.span,rb.span)<delta<min(.65,.12+1.6*max(ra.span,rb.span)):continue
                if not np.any(a&b) and _depth_gap(pa,pb,z):edges.add((j,i))
        participating={i for e in edges for i in e}
        old=list(self.tracks);score=np.zeros((len(rows),len(old)))
        for i in participating:
            for j,k in enumerate(old):
                track=self.tracks[k];r=rows[i][-1]
                # Most regions cannot hit the immutable anchor. No second
                # nearest-neighbor query is needed when the min is already zero
                # or when the latest measurement *is* the anchor.
                a=_score(r,track.anchor)
                score[i,j]=min(a,_score(r,track.last)) if a and track.anchor is not track.last else a
        matched={}
        for i in sorted(participating):
            if not old:break
            j=int(np.argmax(score[i]));best=score[i,j]
            rival=max(0.,max(np.delete(score[i],j),default=0.),max(np.delete(score[:,j],i),default=0.))
            if best>=.62 and best-rival>=.075:matched[i]=old[j]
        # Both endpoints must win independently. Test preservation of their
        # observed separation vector, in a common source frame (not world GT).
        output=set()
        for i,j in sorted(edges):
            a,b=matched.get(i),matched.get(j)
            if a is None or b is None or a==b or b not in self.tracks[a].rivals:continue
            ta,tb=self.tracks[a],self.tracks[b]
            v=tb.anchor.center-ta.anchor.center;w=rows[j][-1].center-rows[i][-1].center
            if np.linalg.norm(v-w)>.035+.20*np.linalg.norm(v):continue
            for k,tr in ((i,ta),(j,tb)):
                if (np.linalg.norm(tr.pose[:3,3]-pose[:3,3])>=.025
                        or tr.pose[:3,2]@pose[:3,2]<math.cos(math.radians(2.5))):output.add(k)
        if not self.joint_history:
            # Same proposals, contemporary depth openings, appearance, location,
            # motion, reciprocal match and numeric budgets; remove only the
            # requirement that a previously separated peer was independently
            # recognized in a compatible position again.
            output={i for i,k in matched.items() if
                    np.linalg.norm(self.tracks[k].pose[:3,3]-pose[:3,3])>=.025
                    or self.tracks[k].pose[:3,2]@pose[:3,2]<math.cos(math.radians(2.5))}
        # Never spawn a second interpretation over a plausible but contested
        # incumbent. Missing observations expire; a fresh pair then gets new IDs.
        assign=dict(matched)
        for i in sorted(participating):
            if i in assign or max(score[i],default=0.)>.47:continue
            if len(self.tracks)>=48:break
            self.serial+=1;r=rows[i][-1]
            self.tracks[self.serial]=Track(r,r,pose.copy(),stamp,set());assign[i]=self.serial
        for i,j in edges:
            if i in assign and j in assign and assign[i]!=assign[j]:
                self.tracks[assign[i]].rivals.add(assign[j]);self.tracks[assign[j]].rivals.add(assign[i])
        surfaces=[];overlay=[]
        for i in sorted(output):
            if len(surfaces)>=6:break
            k=matched[i];_,pix,xyz,_,r=rows[i];self.tracks[k].last=r;self.tracks[k].stamp=stamp
            name='mask:part:contrast:'+str(k)
            surfaces.append(dict(local_id='contrast-segment:'+str(k),entity_id=name,quality=float(score[i,old.index(k)]),
                                 points_camera=xyz,dino=r.descriptor,clip=None,observation_support='current_mask_depth'))
            overlay.append((name,pix))
        self.diagnostics=dict(regions=len(rows),separating_pairs=len(edges),confirmed=len(surfaces),tracks=len(self.tracks))
        if self.recall is not None:
            certified={i:matched[i] for i in sorted(output)[:6]}
            solo=self.recall.observe(rows,certified,self.tracks,stamp,pose,K,step,z,_score,6-len(surfaces))
            for i,(k,q) in solo.items():
                _,pix,xyz,_,r=rows[i];name='mask:part:contrast:'+str(k)
                surfaces.append(dict(local_id='contrast-segment:'+str(k),entity_id=name,quality=q,
                    points_camera=xyz,dino=r.descriptor,clip=None,observation_support='current_mask_depth',
                    recognition_only=True))
                overlay.append((name,pix))
            self.diagnostics['reobserved']=len(solo)
        return surfaces,overlay


def lift_pixels(overlays,depth,step):
    """Only paint high-resolution sites agreeing with their measured range cell."""
    if not overlays:return []
    h,w=depth.shape;z=depth[::step,::step].repeat(step,0).repeat(step,1)[:h,:w]
    valid=np.isfinite(depth)&np.isfinite(z)&(np.abs(depth-z)<.022+.008*z)
    return [(e,m.repeat(step,0).repeat(step,1)[:h,:w]&valid) for e,m in overlays]
