"""Revisable, capture-grounded local fragment membership. One instance per source session.

The raw observations and fixed-C output are inputs, never state to rewrite. A
fragment is a short track of measured surfaces; its proposed owner can change.
No graph poses, peer labels, text prompts, training labels or new inference.
"""
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from collab_contrast_witness import _depth_gap
from collab_object_recovery import (_candidates, _contested_surface, _different,
                                    _free_space, _project, _world)


@dataclass(eq=False)
class _Witness:
    view: object
    depth: np.ndarray       # actual depth around this silhouette, including occluders
    origin: tuple
    stamp: int
    anchor: object         # an exclusive positive name from native/fixed-C; never our output
    tentative: object      # suggested owner, not a second positive vote


@dataclass(eq=False)
class _Part:
    key: int
    first: int
    last: int
    views: list
    owner: object = None
    state: str = 'tentative'
    free: int = 0
    separated: set = field(default_factory=set)


def _label(names, slot):
    return names[int(slot)-1] if names else str(int(slot))


def _owner(region, raster, names, tentative):
    """Keep the original vote scoped to THIS measured component, never an ID-wide alias."""
    z=raster[region.mask]
    slots,counts=np.unique(-z[z < -1]-1 if tentative else z[z>0],return_counts=True)
    if not len(slots):return None
    i=int(counts.argmax()); n=int(counts[i]); slot=int(slots[i])
    minimum=.65 if tentative else .34
    if n<max(8,minimum*region.area) or counts.sum()-n>.06*region.area:return None
    if not tentative and n<.78*np.count_nonzero(raster==slot):return None
    return _label(names,slot)


def _slot(label,palette):
    if not label:return 0
    if palette:return palette.index(label)+1 if label in palette else 0
    return int(label) if label.isdecimal() else 0


def _reserved(region,label,tag,base,palette,z,k):
    """Source measurements reserve both ends of a proposed membership.

    A real measured part can be physically separated from other parts of the
    SAME piece of furniture (e.g. legs). Don't manufacture a new object for
    its tentative sites while its source already confidently owns another part.
    Nor can an independently tracked name be extended if its current positive
    surface is elsewhere, or a differently named positive owns the same
    connected surface. Absence of ownership alone never establishes separation.
    """
    slot=_slot(label,palette);original=_slot(tag,palette)
    if original and tag!=label and (base==original).any():return True
    if slot:
        selected=base==slot
        if np.count_nonzero(selected&region.mask)<.78*np.count_nonzero(selected):return True
    others=np.where((base>0)&(base!=slot),base,0)
    return bool(others.any() and _contested_surface(region,others,z,k))


def _shot(r,z,stamp,anchor,tentative):
    v=r.view;h,w=v.depth.shape
    x=max(0,v.x-12);y=max(0,v.y-12)
    return _Witness(v,z[y:v.y+h+12,x:v.x+w+12].copy(),(x,y),stamp,anchor,tentative)


def _ray_support(xyz, target):
    """Matches must be observed; occlusion/missing range is not contradiction or agreement."""
    v=target.view;x,y,d=_project(xyz,v.k,v.pose)
    xx=x-target.origin[0];yy=y-target.origin[1]
    ok=(xx>=0)&(yy>=0)&(xx<target.depth.shape[1])&(yy<target.depth.shape[0])&(d>.18)
    measured=np.zeros(len(d),np.float32);measured[ok]=target.depth[yy[ok],xx[ok]]
    valid=ok & np.isfinite(measured)&(measured>.18)&(measured<7.)
    tol=.035+.012*d
    testable=valid&(measured>=d-tol)   # rays ending in front of this sample cannot test it
    xx=x-v.x;yy=y-v.y
    inside=testable&(xx>=0)&(yy>=0)&(xx<v.depth.shape[1])&(yy<v.depth.shape[0])
    hit=np.zeros(len(d),bool);hit[inside]=np.abs(v.depth[yy[inside],xx[inside]]-d[inside])<tol[inside]
    return (int(hit.sum()),int(testable.sum()),len(d))


def _score(a,b):
    va,vb=a.view,b.view;s=min(va.span,vb.span)
    if (s<.58*max(va.span,vb.span) or np.linalg.norm(va.center-vb.center)>.04+.34*s
        or va.color @ vb.color<.87):return 0.
    rates=[]
    for xyz,w in ((va.points,b),(vb.points,a)):
        hit,testable,total=_ray_support(xyz,w)
        if hit<max(10,.33*total):return 0.  # a sliver of identical finish is not a match
        rates.append((hit/total,hit/testable))
    raw=[v[0] for v in rates];vis=[v[1] for v in rates]
    if not ((min(raw)>=.48 and max(raw)>=.73)
            or (min(vis)>=.76 and max(raw)>=.48)):return 0.
    return .60*min(vis)+.25*min(raw)+.15*max(raw)


class RevisableParts:
    """Return a separate local object raster and a bounded, revisable graph of observations."""
    def __init__(self):
        self._next=0
        self.reset_continuity()

    def reset_continuity(self):
        self._parts={};self._stamp=None;self._cal=None
        self._events=deque(maxlen=32);self.diagnostics={}

    def _set(self,p,state,owner,why):
        if (p.state,p.owner)!=(state,owner):
            self._events.append(dict(fragment_id=p.key,stamp_ns=self._stamp,from_owner=p.owner,
                object_id=owner,state=state,reason=why))
        p.state,p.owner=state,owner

    def snapshot(self):
        return dict(scope='source_local_part_membership',capture_stamp_ns=self._stamp,nodes=[
            dict(fragment_id=p.key,object_id=p.owner,state=p.state,first_stamp_ns=p.first,
                 last_stamp_ns=p.last,observed_now=p.last==self._stamp,
                 support_centroid_local_m=p.views[-1].view.center.tolist(),
                 observations=[dict(stamp_ns=s.stamp,source_owner=s.anchor,tentative_owner=s.tentative)
                               for s in p.views],separate_from=sorted(p.separated))
            for p in self._parts.values()],events=[dict(e) for e in self._events])

    def observe(self,*,stamp,depth,K,pose,bgr,owners,local_ids=(),masks=(),step=4,calibration=None,
                base_owners,base_ids=()):
        raw=np.asarray(owners);base=np.asarray(base_owners);names=tuple(map(str,local_ids))
        bn=tuple(map(str,base_ids));stamp=int(stamp)
        if self._cal!=calibration:self.reset_continuity()
        if self._stamp is not None and stamp<=self._stamp:return base,bn
        if (not isinstance(step,(int,np.integer)) or not 1<=step<=16 or raw.ndim!=2
            or raw.size==0 or raw.size>160000 or raw.dtype.kind!='i' or base.dtype.kind!='i'
            or base.shape!=raw.shape or depth.ndim!=2 or depth[::step,::step].shape!=raw.shape
            or bgr.dtype!=np.uint8 or bgr.shape!=(*depth.shape,3) or np.shape(K)!=(3,3)
            or np.shape(pose)!=(4,4) or not np.isfinite(K).all() or not np.isfinite(pose).all()
            or min(K[0,0],K[1,1])<=0):return base,bn
        for rr,pal in ((base,bn),(raw,names)):
            high=max(int(rr.max(initial=0)),-int(rr.min(initial=0))-1)
            if high>8192 or (pal and high>len(pal)) or len(set(pal))!=len(pal):return base,bn
            if any(k.startswith('object:part:') for k in pal):return base,bn
        self._cal=calibration;self._stamp=stamp
        k=np.asarray(K,dtype=float).copy();k[:2]/=step
        pose=np.array(pose,float,copy=True);z=np.ascontiguousarray(depth[::step,::step],dtype=np.float32)
        for key,p in list(self._parts.items()):
            p.free=p.free+1 if _free_space(p.views[-1].view,z,k,pose) else 0
            if p.free>=2 or stamp-p.last>120_000_000_000:
                self._set(p,'withdrawn',None,'free_space' if p.free>=2 else 'inactive')
                del self._parts[key]
        for p in self._parts.values():p.separated.intersection_update(self._parts)
        regs=_candidates(raw,names,masks,z,k,pose,bgr[::step,::step])
        shots=[_shot(r,z,stamp,_owner(r,base,bn,False),_owner(r,raw,names,True)) for r in regs]
        active=list(self._parts.values());winners={};rivals=0
        scores=np.zeros((len(shots),len(active)));support={}
        for i,s in enumerate(shots):
            for j,p in enumerate(active):
                matches=[(v,_score(s,v)) for v in p.views]
                scores[i,j]=max(v for _,v in matches)
                if scores[i,j]:support[i,p.key]=[v for v,value in matches if value>0]
        for i,s in enumerate(shots):
            if len(active) and scores[i].max()>0:
                j=int(scores[i].argmax())
                if scores[i,j]-max(np.max(np.delete(scores[i],j),initial=0),
                                   np.max(np.delete(scores[:,j],i),initial=0))<.12:
                    rivals+=1;continue
                p=active[j]
            elif len(self._parts)<64:
                self._next+=1;p=_Part(self._next,stamp,stamp,[s]);self._parts[p.key]=p
            else:continue
            winners[i]=p
        # A common *tentative* owner seen on two separated bodies is not a parent.
        # Require a measured depth gap, not an arbitrary mask seam on one surface.
        by_name={}
        for i,p in winners.items():
            if shots[i].tentative:by_name.setdefault(shots[i].tentative,[]).append(i)
        for indices in by_name.values():
            for ii,i in enumerate(indices):
                for j in indices[ii+1:]:
                    if np.any(regs[i].mask&regs[j].mask):continue
                    def center(r):
                        y,x=np.nonzero(r.mask);ix=int(np.argmin((y-np.median(y))**2+(x-np.median(x))**2))
                        return x[ix],y[ix],z[y[ix],x[ix]]
                    if _depth_gap(center(regs[i]),center(regs[j]),z):
                        winners[i].separated.add(winners[j].key);winners[j].separated.add(winners[i].key)
        claims=[];changes=0;reservations=0
        for i,p in winners.items():
            r,s=regs[i],shots[i];p.last=stamp
            old=support.get((i,p.key),())
            independent=[v for v in old if _different(v.view.pose,pose)]
            anchors={v.anchor for v in (*old,s) if v.anchor}
            if len(anchors)>1:
                self._set(p,'withdrawn',None,'competing_positive_measurements')
                p.views=[s];continue
            if independent:
                # Only direct independent data can confirm a new membership. Never
                # feed back our own labelled output or transfer labels through an alias chain.
                prior={v.anchor for v in independent if v.anchor}
                label=next(iter(prior)) if len(prior)==1 else None
                tag=s.tentative
                native_slot=_slot(tag,names);base_slot=_slot(tag,bn)
                same_tag=tag and any(v.tentative==tag for v in independent)
                separated=bool(p.separated) and same_tag
                if separated and label==tag:label=None
                if label is None and not anchors and same_tag:
                    if separated:
                        label=f'object:part:{p.key}'
                    elif len(by_name.get(tag,()))==1 and (not base_slot or not (base==base_slot).any()):
                        # Do not promote a numeric owner spanning the room; it may
                        # be a wall or an accidental part-to-object aggregation.
                        sites=(raw==-native_slot-1)
                        if np.count_nonzero(sites&r.mask)>=.80*np.count_nonzero(sites):label=tag
                if label and not anchors and not separated and _contested_surface(r,raw,z,k):
                    label=None
                if label and not (len(anchors)==1 and next(iter(anchors))!=label):
                    self._set(p,'confirmed',label,'split_separated_parts' if separated else 'independent_measured_view')
                elif p.owner and (separated or (anchors and p.owner not in anchors)):
                    self._set(p,'withdrawn',None,'competing_membership')
            # A stationary repeat can measure an existing membership but not promote it.
            if old and p.owner and _reserved(r,p.owner,s.tentative,base,bn,z,k):
                # Contradiction is a state transition, not just hiding the paint.
                self._set(p,'withdrawn',None,'current_surface_reserved')
                reservations+=1
            if (old and p.owner and p.state=='confirmed' and (not anchors or p.owner in anchors)
                and (not p.separated or not s.tentative or p.owner!=s.tentative)):
                y,x=np.nonzero(r.mask)
                xyz=_world(x,y,z[y,x],k,pose)
                supported=np.logical_or.reduce([v.view.contains(xyz) for v in old])
                # If an unlike native name is challenged, require two direct,
                # positive source anchors for the proposed replacement; otherwise abstain.
                valid=(raw[y,x]<=0)&(base[y,x]<=0)
                for code in np.unique(raw[y,x][raw[y,x]<-1]):
                    native=_label(names,-int(code)-1)
                    if native!=p.owner and not (p.separated and s.tentative==native):
                        if sum(v.anchor==p.owner for v in old)<2:valid&=raw[y,x]!=code
                chosen=supported&valid
                if np.count_nonzero(chosen)>=7:
                    ix=y[chosen]*raw.shape[1]+x[chosen]
                    claims.append((p.owner,ix))
            if (all(_different(s.view.pose,v.view.pose) for v in p.views)
                and len(p.views)<3):
                p.views.append(s)
        out=base;palette=list(bn)
        if claims:
            if not palette:palette=[str(n) for n in range(1,max(int(base.max(initial=0)),-int(base.min(initial=0))-1)+1)]
            lookup={v:i+1 for i,v in enumerate(palette)};votes=np.zeros(raw.size,np.int32)
            freq=Counter(l for l,_ in claims)
            for label,idx in claims:
                if freq[label]>1:continue # a name cannot claim disjoint fragments without independent grouping
                if label not in lookup:palette.append(label);lookup[label]=len(palette)
                votes[idx]=np.where(votes[idx]==0,lookup[label],-1)
            ok=votes.reshape(raw.shape)>0
            if ok.any():
                out=base.astype(np.int32,copy=True);out[ok]=votes.reshape(raw.shape)[ok]
                changes=int(ok.sum())
            else:palette=list(bn)
        self.diagnostics=dict(fragments=len(self._parts),confirmed=sum(p.state=='confirmed' for p in self._parts.values()),reserved=reservations,
                              rivals=rivals,changed_sites=changes,regions=len(regs))
        return out,tuple(palette)
