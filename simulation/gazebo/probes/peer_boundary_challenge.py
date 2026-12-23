"""Reproducible, target-only mask corruption for a *diagnostic* positive control.

Each condition changes at most three compact regions/pairs before the peer is
consulted. An injected mistake in mask construction is not an oracle instance
label: neighboring masks may belong to one physical object, and an original
mask may itself be mixed. Grade with independent simulator truth after replay.
"""
from dataclasses import replace
from itertools import combinations

import cv2
import numpy as np

from peer_boundary_geometry import Region


def _sources(frame):
    z=frame.depth_m; valid=np.isfinite(z)&(z>.18)&(z<7.)
    choices=[]
    for r in frame.regions:
        m=r.mask&valid; y,x=np.nonzero(m)
        if not (32<=len(y)<=min(4000,.18*m.size)):continue
        h,w=np.ptp(y)+1,np.ptp(x)+1;area=len(y)
        if min(h,w)<5 or h*w>.22*m.size or area/(h*w)<.26:continue
        n,cc,stats,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        if n<2 or np.max(stats[1:,cv2.CC_STAT_AREA])<.9*area:continue
        feature=np.asarray(r.feature) if r.feature is not None else np.empty(0)
        if feature.ndim!=1 or not feature.size or not np.isfinite(feature).all() or np.linalg.norm(feature)<1e-8:continue
        choices.append((r,m,area,(int(x.min()),int(y.min()),int(x.max()),int(y.max())),float(np.median(z[m]))))
    # Bound quadratic pairing, no confidence from the evaluated system.
    return sorted(choices,key=lambda q:(-q[2],q[0].key))[:32],valid


def _additions(frame, replacements, omit):
    if not replacements:return None
    # Preserve the original bank and every untouched proposal. Put injected
    # regions first within a bounded matcher budget; report capped matches there.
    return replace(frame, regions=tuple(replacements)+tuple(r for r in frame.regions if r.key not in omit))


def _under(frame,candidates,valid):
    pairs=[]
    for a,b in combinations(candidates,2):
        x,y=a[3],b[3]
        dx=max(0,x[0]-y[2]-1,y[0]-x[2]-1);dy=max(0,x[1]-y[3]-1,y[1]-x[3]-1)
        if max(dx,dy)>12 or min(a[2],b[2])<.25*max(a[2],b[2]):continue
        if abs(a[4]-b[4])>.12+.18*min(a[4],b[4]) or np.any(a[1]&b[1]):continue
        # Must be two nearby regions, not merely two interleaved bboxes.
        x0=min(x[0],y[0]);y0=min(x[1],y[1]);x1=max(x[2],y[2])+1;y1=max(x[3],y[3])+1
        crop=np.s_[y0:y1,x0:x1]
        distance=cv2.distanceTransform((~a[1][crop]).astype(np.uint8),cv2.DIST_L2,5)
        dist=float(np.min(distance[b[1][crop]]))
        if dist>13:continue
        score=min(a[2],b[2])**.5/(1+.08*dist)
        pairs.append((-score,a[0].key,b[0].key,a,b))
    replace_masks=[];omit=set();occupied=np.zeros_like(valid)
    for _,_,_,a,b in sorted(pairs,key=lambda q:q[:3]):
        if a[0].key in omit or b[0].key in omit:continue
        union=a[1]|b[1]
        if np.count_nonzero(union&occupied)>.08*union.sum():continue
        # A compact merged hull covers the measured sites in the intervening
        # strip as a bad mask might. Never impute depth where it is unknown.
        py,px=np.nonzero(union); poly=cv2.convexHull(np.column_stack((px,py)).astype(np.int32))
        blob=np.zeros(union.shape,np.uint8);cv2.fillConvexPoly(blob,poly,1)
        blob=blob.astype(bool)&valid
        if blob.sum()>2.4*union.sum():continue
        va=a[0].feature;vb=b[0].feature
        if np.shape(va)!=np.shape(vb):continue
        vec=a[2]*np.asarray(va,dtype=float)/np.linalg.norm(va)+b[2]*np.asarray(vb,dtype=float)/np.linalg.norm(vb)
        norm=np.linalg.norm(vec)
        if norm<1e-8:continue
        key='fault:under:'+str(len(replace_masks))+':'+a[0].key+'+'+b[0].key
        replace_masks.append(Region(key,blob,(vec/norm).astype(np.float32)))
        omit.update((a[0].key,b[0].key));occupied|=blob
        if len(replace_masks)==3:break
    return _additions(frame,replace_masks,omit)


def _over(frame,candidates,valid):
    replace_masks=[];omit=set();occupied=np.zeros_like(valid)
    for r,m,area,_,_ in candidates:
        if np.count_nonzero(occupied&m)>.08*area:continue
        y,x=np.nonzero(m)
        yaxis=np.ptp(y)>np.ptp(x);coords=y if yaxis else x
        mid=int(np.median(coords));low=coords<mid-2;high=coords>mid+2
        if min(low.sum(),high.sum())<max(14,.22*area):continue
        sides=[]
        for keep in (low,high):
            part=np.zeros(m.shape,bool);part[y[keep],x[keep]]=True
            n,_,s,_=cv2.connectedComponentsWithStats(part.astype(np.uint8),connectivity=8)
            if n<2 or np.max(s[1:,cv2.CC_STAT_AREA])<.88*part.sum():break
            sides.append(part)
        if len(sides)!=2:continue
        key='fault:over:'+str(len(omit))+':'+r.key+':'
        replace_masks.extend(Region(key+str(i),side,r.feature) for i,side in enumerate(sides))
        omit.add(r.key);occupied|=m
        if len(omit)==3:break
    return _additions(frame,replace_masks,omit)


def inject(frame,challenge):
    """Return a separate altered proposal bank or None if fault not applicable."""
    if challenge=='none':return frame
    if challenge not in ('under','over'):raise ValueError('Unknown boundary challenge')
    if any(r.key.startswith('fault:') for r in frame.regions):raise ValueError('Expected unaltered source frame')
    candidates,valid=_sources(frame)
    return (_under if challenge=='under' else _over)(frame,candidates,valid)
