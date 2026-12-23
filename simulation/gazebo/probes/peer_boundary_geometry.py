"""Reversible peer boundary *proposals*. No labels, global IDs, or estimator feedback.

Inputs use axial metric depth and grid-calibrated intrinsics. Split = peer's
two depth-separated parts within one receiver region. Join = two receiver
fragments supported by a peer's newly measured 3-D connector. A flat common
plane, a shared name, or a single projected mask cannot certify a join.
All output masks refer to measured receiver samples; hidden measured bridge
points are retained separately in receiver-camera coordinates for later tests.

Diagnostics count each directed, small-to-large region comparison in stages:
*_compared -> *_dino -> *_registered; bilateral overlap and limits follow.
*_tested, *_<reason> and *_proposed count unordered part pairs. Input mask
and proposal caps bound work and are not evidence of failure.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


@dataclass(frozen=True)
class Region:
    key: str
    mask: np.ndarray
    feature: np.ndarray


@dataclass(frozen=True)
class Frame:
    stamp_ns: int
    depth_m: np.ndarray
    K: np.ndarray
    T_local_camera: np.ndarray
    regions: tuple


@dataclass(frozen=True)
class Proposal:
    kind: str
    target_keys: tuple
    peer_keys: tuple
    sides: tuple
    witness: np.ndarray
    witness_xyz: np.ndarray
    evidence: dict
    target_stamp_ns: int
    peer_stamp_ns: int


def _rigid(a):
    a=np.asarray(a)
    return (a.shape==(4,4) and np.isfinite(a).all() and np.allclose(a[3],(0,0,0,1),atol=1e-5)
            and np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-4)
            and abs(np.linalg.det(a[:3,:3])-1.)<1e-4)


def _check(f):
    z=np.asarray(f.depth_m);k=np.asarray(f.K)
    if (z.ndim!=2 or not (1<=z.size<=160000) or k.shape!=(3,3) or not np.isfinite(k).all()
            or min(k[0,0],k[1,1])<=0 or not _rigid(f.T_local_camera)):
        raise ValueError('Expected calibrated depth grid and rigid camera pose')
    if len({r.key for r in f.regions})!=len(f.regions):
        raise ValueError('Region keys must be distinct within this capture')
    for r in f.regions:
        if np.shape(r.mask)!=z.shape or np.asarray(r.mask).dtype!=bool:
            raise ValueError('Region mask must be boolean and aligned to the measured depth grid')


def _valid(d):
    return np.isfinite(d)&(d>.18)&(d<7.)


def _xyz(f,mask):
    y,x=np.nonzero(mask&_valid(f.depth_m));z=f.depth_m[y,x]
    return np.column_stack(((x-f.K[0,2])*z/f.K[0,0],(y-f.K[1,2])*z/f.K[1,1],z))


def _transform(q,T):
    return q@T[:3,:3].T+T[:3,3]


def _project(xyz,f):
    """Z-buffer before depth comparison. Returns matched grid, occluded and contradicted counts."""
    h,w=f.depth_m.shape;ok=_valid(xyz[:,2]);q=xyz[ok]; dz=q[:,2]
    u=np.rint(f.K[0,0]*q[:,0]/dz+f.K[0,2]).astype(int)
    v=np.rint(f.K[1,1]*q[:,1]/dz+f.K[1,2]).astype(int)
    good=(u>=0)&(u<w)&(v>=0)&(v<h)
    ix=v[good]*w+u[good];dz=dz[good]
    # Sorting avoids allocating a full-size float z-buffer for every surface.
    order=np.lexsort((dz,ix));unique,first=np.unique(ix[order],return_index=True)
    zz=dz[order[first]];obs=f.depth_m.ravel()[unique]; valid=_valid(obs)
    tol=.025+.010*zz
    keep=valid&(np.abs(obs-zz)<=tol)
    result=np.zeros((h,w),bool);result.ravel()[unique[keep]]=True
    return result,int((valid&(obs<zz-tol)).sum()),int((valid&(obs>zz+tol)).sum())


def _cos(a,b):
    if a is None or b is None:return -1.
    a=np.asarray(a).ravel();b=np.asarray(b).ravel()
    if not len(a) or a.shape!=b.shape:return -1.
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a@b)/n) if n>1e-9 and np.isfinite(n) else -1.


def _regions(f,stats):
    # Preserve caller's quality order, but do not drop large blobs before a
    # split can test them. Giant unbounded architecture is not a compact part.
    usable=[r for r in f.regions if 12<=np.count_nonzero(r.mask)<=.60*f.depth_m.size]
    stats['regions_over_budget']+=max(0,len(usable)-64)
    return usable[:64]


def _line_witness(z,a,b,kind,envelope=None):
    """Independently measured gap or connector in multiple separated transects.

    Walk profiles *between opposing edges* rather than between mask centroids.
    Rays ending behind BOTH bodies demonstrate a real gap (also for two pots
    at equal range). A join requires a gently varying depth path inside one
    measured mask AND measurable departure from a straight planar bridge.
    Unknown/missing rays do not pass either test.
    """
    axy=np.column_stack(np.nonzero(a))[:,::-1];bxy=np.column_stack(np.nonzero(b))[:,::-1]
    if len(axy)<8 or len(bxy)<8:return None
    if np.count_nonzero(a&b)>.08*min(len(axy),len(bxy)):return None
    delta=np.median(bxy,axis=0)-np.median(axy,axis=0);length=np.linalg.norm(delta)
    if length<3:return None
    axis=delta/length;ac=axy@axis;bc=bxy@axis;normal=np.array([-axis[1],axis[0]])
    an=axy@normal;bn=bxy@normal
    lo=max(np.quantile(an,.07),np.quantile(bn,.07));hi=min(np.quantile(an,.93),np.quantile(bn,.93))
    if hi-lo<2:return None
    witness=np.zeros(z.shape,bool);success=[]
    for t in np.linspace(lo,hi,7):
        ai=np.flatnonzero(np.abs(an-t)<1.15);bi=np.flatnonzero(np.abs(bn-t)<1.15)
        if not len(ai) or not len(bi):continue
        ap=axy[ai[ac[ai].argmax()]];bp=bxy[bi[bc[bi].argmin()]]
        width=(bp-ap)@axis
        if width<2.8 or width>max(12,min(42,.65*length)):continue
        pts=np.rint(np.linspace(ap,bp,int(np.max(np.abs(bp-ap)))+1)).astype(int)
        x,y=pts.T;d=z[y,x]
        if not _valid(d).all():continue
        interior=(~a[y,x])&(~b[y,x])
        if interior.sum()<2:continue
        if kind=='split':
            deep=interior&(d>max(d[0],d[-1])+.055+.01*max(d[0],d[-1]))
            if deep.sum()<2 or deep.sum()<.45*interior.sum():continue
            choose=deep
        else:
            if not envelope[y,x].all():continue
            # A continuous 3D connector must be more than flush coplanar
            # neighbors. Correct perspective depth on a planar line is linear
            # in inverse depth; require shape beyond this noise margin.
            if np.any(np.abs(np.diff(d))>.027+.012*np.minimum(d[1:],d[:-1])):continue
            chord=1./np.linspace(1./d[0],1./d[-1],len(d))
            if np.max(np.abs(d[interior]-chord[interior]))<.018+.005*np.min(d):continue
            choose=interior
        # Repeated rasterizations of the same single line add no evidence.
        center=tuple(np.round(pts[choose].mean(axis=0)).astype(int))
        if any(np.linalg.norm(np.asarray(center)-c)<1.8 for c in success):continue
        success.append(center);witness[y[choose],x[choose]]=True
    return witness if len(success)>=2 and witness.sum()>=5 else None


def _matches(small,large,warped,tag,stats):
    """Shortlist by DINO, then rank by asymmetric measured containment and area."""
    out={r.key:[] for r in large}
    for s in small:
        p=warped[s.key];ix=np.flatnonzero(p)
        for r in large:
            stats[tag+'_compared']+=1
            if _cos(s.feature,r.feature)<.70:continue
            stats[tag+'_dino']+=1
            hits=np.count_nonzero(r.mask.ravel()[ix])
            if hits<12 or hits<.52*len(ix) or hits<.12*np.count_nonzero(s.mask):continue
            stats[tag+'_registered']+=1;out[r.key].append((hits,s))
    for k,v in out.items():
        stats[tag+'_over_budget']+=max(0,len(v)-8)
        out[k]=[s for _,s in sorted(v,key=lambda e:(-e[0],e[1].key))[:8]]
    return out


def _competing(regs,witness,exclude,sides):
    # A nested mask of the entire object is not a third body. A distinct region
    # independently occupying most of the connector is a competing explanation.
    n=int(witness.sum())
    return n>=5 and any(r.key not in exclude and np.count_nonzero(r.mask&witness)>=.56*n
        and not all((r.mask&x).sum()>=.45*max(1,x.sum()) for x in sides)
        and (r.mask&witness).sum()>=.10*r.mask.sum() for r in regs)


def _bypass(z,envelope,sides):
    """A local gap is not a split if the measured foreground reconnects around it.

    Use a conservative band around the observed bodies; connectivity is a
    veto only, never positive evidence for a join (a common plane is not an
    object). This catches handles/arches cut into two by a central transect.
    """
    samples=z[(sides[0]|sides[1])&_valid(z)]
    if samples.size<12:return False
    lo,hi=np.percentile(samples,[5,95])
    mask=envelope&_valid(z)&(z>=lo-.04)&(z<=hi+.04)
    _,components=cv2.connectedComponents(mask.astype(np.uint8),connectivity=4)
    populations=[np.bincount(components[s].ravel(),minlength=int(components.max())+1) for s in sides]
    return bool(np.any((populations[0][1:]>=max(6,.30*sides[0].sum()))
                       &(populations[1][1:]>=max(6,.30*sides[1].sum()))))


def _contested_part(regs,part,exclude):
    """An intersecting non-nested rival owns a material portion of this arm."""
    for r in regs:
        if r.key in exclude:continue
        n=np.count_nonzero(r.mask&part.mask)
        if (.30*part.mask.sum()<=n<.85*part.mask.sum()
            and .30*r.mask.sum()<=n<.85*r.mask.sum()):return True
    return False


def propose(target,peer,T_target_peer,*,stats=None):
    _check(target);_check(peer)
    T=np.asarray(T_target_peer,float)
    if not _rigid(T):raise ValueError('Expected rigid peer-to-target registration')
    stats=Counter() if stats is None else stats
    tr,pr=_regions(target,stats),_regions(peer,stats)
    warp=lambda a,b,M,regions:{r.key:_project(_transform(_xyz(a,r.mask),M),b)[0] for r in regions}
    pp=warp(peer,target,T,pr);tp=warp(target,peer,np.linalg.inv(T),tr)
    split=_matches(pr,tr,pp,'split',stats);join=_matches(tr,pr,tp,'join',stats);out=[]
    def add(kind,tkeys,pkeys,sides,wit,xyz,info):
        if len(out)>=48:stats[kind+'_proposal_cap']+=1;return
        stats[kind+'_proposed']+=1
        out.append(Proposal(kind,tkeys,pkeys,sides,wit,xyz,info,int(target.stamp_ns),int(peer.stamp_ns)))
    for r in tr:
        for x,y in combinations(split[r.key],2):
            stats['split_tested']+=1
            gap=_line_witness(peer.depth_m,x.mask,y.mask,'split')
            if gap is None:stats['split_no_peer_gap']+=1;continue
            sides=tuple(pp[a.key]&r.mask for a in (x,y))
            wit=_line_witness(target.depth_m,*sides,'split')
            if wit is None:stats['split_no_receiver_gap']+=1;continue
            sides=tuple(a&~b for a,b in (sides,sides[::-1]))
            if min(a.sum() for a in sides)<12:continue
            if _bypass(target.depth_m,r.mask,sides):
                stats['split_measured_connection']+=1;continue
            if any(_contested_part(pr,a,{x.key,y.key}) for a in (x,y)):
                stats['split_peer_rival']+=1;continue
            add('split',(r.key,),(x.key,y.key),sides,wit,_xyz(target,wit),
                dict(peer_gap=int(gap.sum()),target_gap=int(wit.sum()),side_sites=[int(s.sum()) for s in sides]))
    for r in pr:
        for x,y in combinations(join[r.key],2):
            stats['join_tested']+=1
            if np.count_nonzero(x.mask&y.mask)>.08*min(x.mask.sum(),y.mask.sum()):
                stats['join_target_overlap']+=1;continue
            arms=tuple(tp[a.key]&r.mask for a in (x,y))
            bridge=_line_witness(peer.depth_m,*arms,'join',envelope=r.mask)
            if bridge is None:stats['join_no_3d_connector']+=1;continue
            if _competing(pr,bridge,{r.key},arms):stats['join_peer_rival']+=1;continue
            sides=tuple(pp[r.key]&a.mask&~b.mask for a,b in ((x,y),(y,x)))
            if min(a.sum() for a in sides)<12:stats['join_insufficient_receiver_sites']+=1;continue
            xyz=_transform(_xyz(peer,bridge),T);wit,occ,free=_project(xyz,target)
            # Occluded is OK for a seed only; free space, out of image or
            # missing range do not establish a bridge in the receiver.
            if (free>max(1,.08*len(xyz)) or wit.sum()+occ<.45*len(xyz)
                or _line_witness(target.depth_m,*sides,'split') is not None):
                stats['join_receiver_contradiction']+=1;continue
            if _competing(tr,wit,{x.key,y.key},sides):stats['join_receiver_rival']+=1;continue
            add('join',(x.key,y.key),(r.key,),sides,wit,xyz,
                dict(peer_connector=int(bridge.sum()),receiver_observed=int(wit.sum()),receiver_occluded=int(occ),
                     side_sites=[int(s.sum()) for s in sides]))
    return out


def verify(proposal,target,later):
    """Score only a new receiver capture; return evidence, never rewrite its IDs.

    Positive checks require both measured arms, independent receiver masks,
    and actual measured gap/connector geometry. Nearer/missing surfaces cannot
    promote an edit. A conflicting later topological witness rejects it.
    """
    _check(later)
    if int(target.stamp_ns)!=proposal.target_stamp_ns:raise ValueError('Mismatching seed capture')
    T=np.linalg.inv(later.T_local_camera)@target.T_local_camera
    if (later.stamp_ns<=max(proposal.target_stamp_ns,proposal.peer_stamp_ns)
        or (np.linalg.norm(T[:3,3])<.06 and np.trace(T[:3,:3])>1+2*np.cos(np.deg2rad(5)))):
        return 'not_independent'
    sides=tuple(_project(_transform(_xyz(target,m),T),later)[0] for m in proposal.sides)
    if any(n.sum()<max(8,.20*p.sum()) for n,p in zip(sides,proposal.sides)):return 'unobserved'
    if (sides[0]&sides[1]).sum()>.10*min(m.sum() for m in sides):return 'ambiguous'
    seed={r.key:r for r in target.regions}
    features=[seed[k].feature for k in proposal.target_keys]
    if len(features)==1:features=features*2
    choices=[]
    for i,s in enumerate(sides):
        other=sides[1-i]
        choices.append([(r,float((r.mask&other).sum())/other.sum()) for r in _regions(later,Counter())
            if _cos(r.feature,features[i])>=.70 and (r.mask&s).sum()>=.62*s.sum()])
    separate=any(a.key!=b.key and av<=.15 and bv<=.15
                 for a,av in choices[0] for b,bv in choices[1])
    common=[a for a,_ in choices[0] if any(b.key==a.key for b,_ in choices[1])]
    split=separate and _line_witness(later.depth_m,*sides,'split') is not None
    if split and any(_bypass(later.depth_m,r.mask,sides) for r in common):
        return 'ambiguous'
    join=False
    for r in common:
        bridge=_line_witness(later.depth_m,*sides,'join',envelope=r.mask)
        if bridge is None or _competing(later.regions,bridge,{r.key},sides):continue
        if proposal.kind=='join':
            # The particular original peer connector—not merely a different
            # patch touching this silhouette—must now be observed by receiver.
            ww,_,free=_project(_transform(proposal.witness_xyz,T),later)
            if (ww.sum()<max(4,.4*len(proposal.witness_xyz)) or free>max(1,.08*len(proposal.witness_xyz))
                or (ww&r.mask).sum()<.85*ww.sum()):continue
        join=True;break
    if split and join:return 'ambiguous'
    if split:return 'confirmed' if proposal.kind=='split' else 'contradicted'
    if join:return 'confirmed' if proposal.kind=='join' else 'contradicted'
    return 'ambiguous'
