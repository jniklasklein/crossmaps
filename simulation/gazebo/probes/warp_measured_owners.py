"""Causal depth-warp treatment, downstream of an unchanged local mapper (offline only).

Only a currently measured, unowned native surface can acquire a previous native
owner. Never write into a source map, use a display overlay, invent a surface or
seed the next frame with an inferred ID. No simulator or peer inputs.
"""
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'))
from collab_frame_warp import warp_labels


def _features(s):
    v=s.get('capture_dino')
    if v is None:v=s.get('dino')
    if v is None:return None
    v=np.asarray(v,np.float32)
    if v.ndim!=1 or not v.size or not np.isfinite(v).all():return None
    norm=np.linalg.norm(v)
    return v/norm if norm>1e-6 else None


def _geometry(f,step):
    z=np.asarray(f['depth'])
    k=np.array(f['K'],dtype=np.float64,copy=True)
    k[:2]/=step
    return z[::step,::step],k


def _support(s,k,z):
    p=np.asarray(s['points_camera'])
    if p.ndim!=2 or p.shape[1]!=3:raise ValueError('invalid measured surface points')
    p=p[np.isfinite(p).all(axis=1)&(p[:,2]>.1)]
    uv=p@k.T
    y,x=np.rint(uv[:,:2]/uv[:,2:]).astype(np.int64).T[::-1]
    ok=(x>=0)&(y>=0)&(y<z.shape[0])&(x<z.shape[1])
    x,y,depth=x[ok],y[ok],p[ok,2]
    ok=np.abs(z[y,x]-depth)<=.025+.008*depth
    return np.unique(y[ok]*z.shape[1]+x[ok])


def _seed(z,rows,masks,step):
    """Use native measured owner points, restricted to short depth-consistent support.

    On dense clips raw current segmentation masks may add measured support. On
    keyframe-only captures the partial mask is reconstructed without pretending
    that missing full frame segmentations or intermediate cameras were saved.
    """
    owners=sorted({eid for _,eid,ix,feat in rows if eid is not None and len(ix)})
    slots={o:i+1 for i,o in enumerate(owners)}
    seed=np.zeros(z.shape,np.int32); flat=seed.ravel()
    for _,eid,ix,_ in rows:
        if eid is None:continue
        n=slots.get(eid)
        if n is None:continue
        flat[ix]=np.where((flat[ix]==0)|(flat[ix]==n),n,-1)
    if not np.any(seed>0):return seed.clip(min=0),owners
    dist,nearest=cv2.distanceTransformWithLabels((seed==0).astype(np.uint8),
                            cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    site=seed!=0
    lab=np.zeros(nearest.max()+1,np.int32);depth=np.full(lab.size,np.nan,np.float32)
    lab[nearest[site]]=seed[site];depth[nearest[site]]=z[site]
    with np.errstate(invalid='ignore'):
        same_z=(z>0)&np.isfinite(z)&(np.abs(z-depth[nearest])<=.025+.008*z)
    labels=np.where((dist<=3)&same_z,lab[nearest],0).clip(min=0).astype(np.int32)
    if masks is not None:
        # A mask has to agree with measured ownership. No new object from a
        # predicted silhouette; never extend over a large unsupported interior.
        extension=np.zeros_like(labels)
        for m in masks:
            mask=np.asarray(m,dtype=bool)[::step,::step]
            if mask.shape!=z.shape:raise ValueError('raw mask/depth mismatch')
            votes=seed[mask];votes=votes[votes>0]
            if len(votes)<8:continue
            counts=np.bincount(votes);winner=int(counts.argmax())
            if counts[winner]<.90*len(votes):continue
            add=mask & (dist<=7)&same_z&(lab[nearest]==winner)&(labels==0)
            extension[add]=winner
        labels=np.where(labels>0,labels,extension)
    return labels,owners


class MeasuredOwnerWarp:
    def __init__(self,max_gap_s=12.,step=4):
        if not 0<max_gap_s<=30 or type(step) is not int or not 1<=step<=8:raise ValueError('invalid warp budget')
        self.max_gap_s,self.step=max_gap_s,step
        self.prev={}

    def observe(self,frame):
        tic=time.perf_counter()
        src=(frame['robot_id'],frame['session_id']); stamp=int(frame['stamp_ns'])
        z,k=_geometry(frame,self.step)
        T=frame['T_local_camera'];cal=frame['calibration_id']
        rows=[]
        for s in frame['surfaces']:
            if not str(s['local_id']).isdecimal():continue
            raw=s.get('entity_id')
            if raw is not None and not str(raw).isdecimal():continue
            rows.append((s,None if raw is None else str(raw),_support(s,k,z),_features(s)))
        previous=self.prev.get(src[0]); gap=None
        updates={}; diag=Counter()
        if previous is not None:
            session,pc,ps,pk,pt,pz,pl,owners,features=previous
            gap=(stamp-ps)*1e-9
            if session==src[1] and gap<=0:raise ValueError('nonmonotonic source frame')
            if session!=src[1] or cal!=pc or pk.shape!=k.shape or not np.allclose(k,pk) or pz.shape!=z.shape:
                diag['calibration_or_session_reset']+=1
            elif gap>self.max_gap_s:diag['gap_reset']+=1
            else:
                diag['pair']+=1
                warped=warp_labels(pl,pz,pk,pt,z,k,T)
                flat=warped.ravel()
                for s,eid,ix,feat in rows:
                    if eid is not None or len(ix)<12 or feat is None or s.get('quality',0)<.35:continue
                    diag['eligible_unowned']+=1
                    samples=flat[ix];v=samples[samples>0]
                    if not len(v):continue
                    n=np.bincount(v);w=int(n.argmax())
                    if n[w]<8 or n[w]<.60*len(ix) or n[w]<.90*len(v):continue
                    owner=owners[w-1]
                    if not any(a.shape==feat.shape and float(a@feat)>=.80 for a in features[owner]):continue
                    # The supporting patch must span the current measurement,
                    # not just touch a bookcase behind one corner of a book.
                    y,x=np.divmod(ix,z.shape[1]);matches=samples==w
                    if any((np.ptp(axis[matches])+1)<.50*(np.ptp(axis)+1) for axis in (x,y)):continue
                    updates[str(s['local_id'])]=owner
        seed,owners=_seed(z,rows,frame.get('_proposal_masks'),self.step)
        features={o:[] for o in owners}
        for _,eid,ix,feat in rows:
            if eid in features and feat is not None and len(ix):features[eid].append(feat)
        # Prior comes exclusively from original current measurements, not updates.
        self.prev[src[0]]=(src[1],cal,stamp,k,np.array(T,copy=True),z.copy(),seed,owners,features)
        out=dict(frame,surfaces=[dict(s,entity_id=updates[str(s['local_id'])])
                  if str(s['local_id']) in updates else s for s in frame['surfaces']])
        return out,dict(**diag,recovered=len(updates),gap_s=gap,ms=(time.perf_counter()-tic)*1e3)


def apply_frame_warp(frames,*,max_gap_s=12.,step=4):
    warp=MeasuredOwnerWarp(max_gap_s,step);out=[];diags=[]
    for f in frames:
        g,d=warp.observe(f);out.append(g);diags.append(d)
    ms=np.array([d['ms'] for d in diags])
    return out,dict(frames=len(out),pairs=sum(d.get('pair',0) for d in diags),
                    eligible_unowned=sum(d.get('eligible_unowned',0) for d in diags),
                    gap_resets=sum(d.get('gap_reset',0) for d in diags),
                    recovered=sum(d['recovered'] for d in diags),
                    warp_pipeline_ms_p50=float(np.median(ms)) if len(ms) else None,
                    warp_pipeline_ms_p95=float(np.percentile(ms,95)) if len(ms) else None)
