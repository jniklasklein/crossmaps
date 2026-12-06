"""Reobserve an existing, measured compact source patch in a current capture.

No tracking from a projected centroid or an oracle silhouette. A distinct
connected RGB-D region must explain depth-visible points of *both* the
original and most recent measured patch, and project most of its fresh
samples back onto those measured surfaces. Never start, grow, or advance
an owner using this secondary path; incumbent observations go first.
"""
import math

import cv2
import numpy as np

from collab_compact_parts import CompactPartTracks
from collab_contact_regions import candidates
from collab_mask_tracks import _known_owner, _seeds
from collab_part_appearance import capture_dino


def visible(local, pose, K, z, step):
    p = (local-pose[:3, 3]) @ pose[:3, :3]
    p = p[np.isfinite(p).all(1) & (p[:,2]>.18)]
    if len(p)<6: return None
    uv = np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step).astype(int)
    good = ((uv >= 0) & (uv < z.shape[::-1])).all(1)
    uv, p = uv[good], p[good]
    if not len(p): return None
    flat=uv[:,1]*z.shape[1]+uv[:,0]
    good=np.abs(z.ravel()[flat]-p[:,2])<.020+.005*p[:,2]
    flat=np.unique(flat[good])
    return flat if len(flat)>=max(6,.18*len(local)) else None


def _near_witness(region,orig,last):
    """Support can come from either partial view; never fill space between them."""
    distance=lambda y: cv2.batchDistance(region,y,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
    radius=min(.035,.020+.042*min(orig.radius,last.radius))
    return np.minimum(distance(orig.p), distance(last.p))<radius**2


def mutual_support(region, expanded_pixels, orig,last, orig_visible,last_visible):
    """Both witnesses must project into the silhouette; most fresh samples must agree."""
    covers=[expanded_pixels.ravel()[v].mean() for v in (orig_visible,last_visible)]
    if min(covers)<.55: return None
    coverage=float(_near_witness(region,orig,last).mean())
    return (coverage,min(covers)) if coverage>=.68 else None


class ReacquiringCompactPartTracks(CompactPartTracks):
    """Bounded continuation; returned overlays are measured, not painted reprojections."""
    def _output_patch(self,kw,flat,step,k,xyz,d):
        # Live policy: keep the measured current silhouette. Fixed-input
        # replays can compare output boundaries without changing track state.
        return flat,xyz,d

    def observe(self, **kw):
        previous=self.last
        output=super().observe(**kw)
        if self.last!=kw['stamp_ns'] or self.last==previous or len(output[0])>=self.limit:return output
        extra,masks=self.reacquire(kw,output)
        return output[0]+extra,output[1]+masks

    def reacquire(self,kw,output):
        extra=[];masks=[]
        current={int(k.split(':')[-1]) for k,_ in output[1]}
        stamp=kw['stamp_ns']
        if not any(i not in current and t[2]>t[3] and stamp-t[2]<=25e9 for i,t in self.tracks.items()):return extra,masks
        pose,K,z0,bgr=kw['T_local_camera'],kw['K'],kw['depth'],kw['bgr']
        h,w=z0.shape; step=max(2,math.ceil(max(w/320,h/192)))
        z=z0[::step,::step];w0=z.shape[1]
        tracks={}
        for k,(o,l,t,born) in self.tracks.items():
            if stamp-t>25e9:continue
            v,wit=visible(o.p,pose,K,z,step),visible(l.p,pose,K,z,step)
            if v is None or wit is None:continue
            tracks[k]=(o,l,v,wit)
        eligible=[k for k in tracks if k not in current and self.tracks[k][2]>self.tracks[k][3]]
        if not eligible:return extra,masks
        kernel=np.ones((3,3),np.uint8)
        used=np.zeros(z.shape,bool)
        for _,m in output[1]:used|=m[::step,::step]
        seeds=_seeds(kw['existing_surfaces'],K,z,step)
        lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB)
        matches=[]
        for rid,flat in enumerate(candidates(bgr,z0,step)):
            if used.ravel()[flat].mean()>.12:continue
            pix=np.zeros(z.shape,np.uint8);pix.ravel()[flat]=1
            if _known_owner(pix.astype(bool),seeds):continue
            expanded=cv2.dilate(pix,kernel).astype(bool)
            y,x=np.divmod(flat,w0);zv=z[y,x]
            xyz=np.column_stack(((x*step-K[0,2])*zv/K[0,0],(y*step-K[1,2])*zv/K[1,1],zv))
            sel=np.linspace(0,len(xyz)-1,min(128,len(xyz)),dtype=int)
            xyz=np.ascontiguousarray(xyz[sel],np.float32)
            local=np.ascontiguousarray(xyz@pose[:3,:3].T+pose[:3,3],np.float32)
            mid=np.median(local,axis=0); color=np.median(lab[y,x],axis=0)
            d=None
            for k,(o,l,v,wit) in tracks.items():
                if max(np.linalg.norm(p.mid-mid) for p in (o,l))>.055+.43*max(o.radius,l.radius):continue
                if max(np.linalg.norm((p.color-color)*[.60,1.,1.]) for p in (o,l))>26.:continue
                support=mutual_support(local,expanded,o,l,v,wit)
                if support is None:continue
                if d is None:d=capture_dino(kw['dense'],xyz,K)
                if d is None:continue
                sim=min(float(d@p.dino) for p in (o,l))
                if sim<.83:continue
                score=.4*support[0]+.3*support[1]+.3*sim
                matches.append((score,k,rid,flat,xyz,d))
        ranked=sorted(matches,key=lambda r:(-r[0],r[1],r[2]))
        by_owner={};by_region={}
        for score,k,rid,*_ in ranked:
            for index,key,competitor in ((by_owner,k,rid),(by_region,rid,k)):
                best=index.setdefault(key,[])
                if len(best)<2:best.append((score,competitor))
        pixel_ok=None
        for score,k,rid,flat,xyz,d in ranked:
            if k not in eligible or used.ravel()[flat].mean()>.12:continue
            if (any(r!=rid and s>=score-.055 for s,r in by_owner[k]) or
                    any(p!=k and s>=score-.055 for s,p in by_region[rid])):continue
            result=self._output_patch(kw,flat,step,k,xyz,d)
            if result is None:continue
            accepted,new_xyz,d=result
            eid='mask:part:'+str(k);eligible.remove(k);used.ravel()[flat]=1
            pix=np.zeros(z.shape,bool);pix.ravel()[accepted]=True
            if pixel_ok is None:
                repeated=z.repeat(step,0).repeat(step,1)[:h,:w]
                sampled=bgr[::step,::step].repeat(step,0).repeat(step,1)[:h,:w]
                pixel_ok=np.isfinite(z0)&(np.abs(z0-repeated)<.03+.012*repeated)&(cv2.absdiff(bgr,sampled).max(2)<35)
            mask=pix.repeat(step,0).repeat(step,1)[:h,:w]&pixel_ok
            masks.append((eid,mask))
            extra.append(dict(local_id='maskseg:part:'+str(k),entity_id=eid,points_camera=new_xyz,
                dino=d.copy(),clip=None,quality=float(min(.85,score)),support_points=int(mask.sum()),
                observation_support='current_mask_depth'))
            if len(extra)>=min(6,self.limit-len(output[0])):break
        return extra,masks
