"""Causal source-local arbitration before extending a fragment's proposed name.

A nearer occluding strip can divide one object into disconnected masks. It
does not prove that the two sides are one object (or that they are two). Keep
both names as hypotheses. Resolve only on independently measured bridges;
otherwise return the original signed source samples. No persistent ID aliases.
"""
import cv2
import numpy as np

from collab_object_recovery import _different, _world
from collab_revisable_parts import RevisableParts as _FragmentTracker, _label


def _occluded_rivals(component, base, slot, z, k):
    """Find substantial same-range positive patches masked by an actual foreground.

    Trace short image rays outwards. A zero/unknown depth, a background gap,
    or an isolated accidental alignment is not such a witness. Use compact
    metric and image bounds; search directions are independent of gravity.
    """
    rim = component & ~cv2.erode(component.astype(np.uint8), np.ones((3, 3), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT).astype(bool)
    y,x = np.nonzero(rim)
    if len(y) < 3: return {}
    if len(y)>256:
        ix=np.linspace(0,len(y)-1,256,dtype=int); y,x=y[ix],x[ix]
    h,w=z.shape; d=z[y,x]; tol=.035+.012*d
    real=np.isfinite(d)&(d>.18)&(d<7.)
    if not real.any():return {}
    span=float(max(k[0,0],k[1,1])*.20/np.median(d[real]))
    radius=int(np.clip(np.ceil(span),2,40))
    found={}
    for dx,dy in ((0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)):
        live=real.copy()
        for n in range(1,1+radius):
            yy,xx=y+n*dy,x+n*dx
            live &= (yy>=0)&(xx>=0)&(yy<h)&(xx<w)&(n*np.hypot(dx,dy)*d <= .20*max(k[0,0],k[1,1]))
            if not live.any():break
            ix=np.flatnonzero(live); row,col=yy[ix],xx[ix]; zz=z[row,col]; owner=base[row,col]
            if n>=3:
                arrived=(owner>0)&(owner!=slot)&(np.abs(zz-d[ix])<=tol[ix])
                for tag in np.unique(owner[arrived]):
                    j=ix[arrived&(owner==tag)]
                    found.setdefault(int(tag),[]).append(np.stack((y[j],x[j],yy[j],xx[j]),axis=1))
            # Every intervening pixel, first and last included, must genuinely
            # terminate in front of this source sample. Never jump an empty gap.
            live[ix]=np.isfinite(zz)&(zz>.18)&(zz<d[ix]-tol[ix])&~component[row,col]
    result={}
    for tag,group in found.items():
        pairs=np.unique(np.concatenate(group),axis=0)
        if min(len(np.unique(pairs[:,:2],axis=0)),len(np.unique(pairs[:,2:],axis=0)))<4:continue
        # A long wall running behind a free object is not a competing object
        # just because a sliver of it terminates at the right depth.
        ty,tx=np.nonzero(base==tag)
        if np.count_nonzero((ty>=y.min()-radius)&(ty<=y.max()+radius)&
                            (tx>=x.min()-radius)&(tx<=x.max()+radius))<.70*len(ty):continue
        result[tag]=pairs[np.linspace(0,len(pairs)-1,min(len(pairs),48),dtype=int)]
    return result


def _bridging_views(pairs, z, k, pose, witnesses, name):
    """Require two distinct earlier photographs of one anchored, connected face.

    The interpolated points are only queries: each must actually hit measured
    depth inside the earlier compact connected mask. An overlapping 3D box
    or two similar colors cannot establish a bridge.
    """
    ay,ax,by,bx=pairs.T
    a=_world(ax,ay,z[ay,ax],k,pose); b=_world(bx,by,z[by,bx],k,pose)
    # Sample the hidden strip at no more than half a projected grid cell spacing.
    # Limit by the 40-cell ray search above.
    ticks=np.linspace(0,1,1+int(np.ceil(np.max(np.hypot(bx-ax,by-ay))*2)))
    xyz=(a[None,:,:]*(1-ticks[:,None,None])+b[None,:,:]*ticks[:,None,None]).reshape(-1,3)
    support=[]
    for shot in witnesses:
        if shot.anchor!=name or not _different(pose,shot.view.pose):continue
        hit=shot.view.contains(xyz).reshape(len(ticks),len(a)).all(axis=0)
        if hit.sum()>=max(4,.70*len(a)) and all(_different(s.view.pose,shot.view.pose) for s in support):
            support.append(shot)
            if len(support)==2:return support
    return []


def arbitrate(base, bn, proposed, pn, z, k, pose, witnesses, stamp):
    """Apply a veto/decision only to a currently measured nonpositive component."""
    incoming=(proposed>0)&(base<=0)
    if not incoming.any() or not (base>0).any():return proposed,pn,[]
    out=proposed;events=[]
    for slot in np.unique(proposed[incoming]):
        mask=(incoming&(proposed==slot)).astype(np.uint8)
        n,cc,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]<7:continue
            component=cc==i
            rivals=_occluded_rivals(component,base,slot,z,k)
            if not rivals:continue
            # An independently measured bridge can resolve *one* competing name;
            # with multiple candidates we cannot manufacture a global equivalence.
            chosen=None;confirmed=None
            if len(rivals)==1 and not (base==slot).any():
                tag,pairs=next(iter(rivals.items()))
                confirmed=_bridging_views(pairs,z,k,pose,witnesses,_label(bn,tag))
                if confirmed:chosen=tag
            if out is proposed:out=proposed.copy()
            out[component]=base[component]
            sites=0
            if chosen is not None:
                y,x=np.nonzero(component); world=_world(x,y,z[y,x],k,pose)
                keep=np.logical_and.reduce([s.view.contains(world) for s in confirmed])
                if keep.sum()>=7:
                    out[y[keep],x[keep]]=chosen;sites=int(keep.sum())
            events.append(dict(stamp_ns=int(stamp),proposed=_label(pn,slot),
                         competitors=sorted(_label(bn,t) for t in rivals),
                         outcome='independent_surface_bridge' if sites else 'unresolved_occlusion',
                         confirmed_sources=[int(s.stamp) for s in confirmed] if sites else [],
                         reserved_sites=int(component.sum()),resolved_sites=sites))
    return out,pn,events


class RevisableParts(_FragmentTracker):
    """Derived local view; native/C sites and underlying measurements are immutable."""
    def reset_continuity(self):
        super().reset_continuity();self._arbitrations=[]

    def observe(self,**params):
        out,pn=super().observe(**params)
        base=params['base_owners']
        self._arbitrations=[]
        if out is base:return out,pn
        witnesses=[v for part in self._parts.values() if not part.separated and part.state!='withdrawn'
                   for v in part.views if v.stamp<params['stamp'] and v.anchor]
        step=params.get('step',4);k=np.asarray(params['K'],dtype=float).copy();k[:2]/=step
        out,pn,events=arbitrate(base,params.get('base_ids',()),out,pn,params['depth'][::step,::step],k,
                                 params['pose'],witnesses,params['stamp'])
        self._arbitrations=events[:64]
        self.diagnostics.update(arbitrated_components=len(events),reserved_sites=sum(e['reserved_sites'] for e in events),
            resolved_sites=sum(e['resolved_sites'] for e in events),changed_sites=int(np.count_nonzero((base<=0)&(out>0))))
        return out,pn

    def snapshot(self):
        from copy import deepcopy
        return dict(super().snapshot(),boundary_arbitrations=deepcopy(self._arbitrations))
