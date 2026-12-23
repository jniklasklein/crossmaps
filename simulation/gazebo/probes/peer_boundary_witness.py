"""Second-view physical boundary witness, independent of how that view partitioned its masks.

The strict recognizer is unchanged. For its ambiguous cases only, check the
specific predicted 3-D boundary, remeasured arms, and local semantic support.
Separating two observed surfaces is not proof of two lifelong object IDs.
"""
from collections import Counter

import cv2
import numpy as np

import peer_boundary_geometry as g


def _arm_support(regs,features,sides):
    support=set()
    for desc,side in zip(features,sides):
        union=np.zeros_like(side)
        for r in regs:
            hit=(side&r.mask).sum()
            if (hit>=max(6,.12*side.sum(),.07*r.mask.sum()) and g._cos(r.feature,desc)>=.70):
                union |= r.mask&side
                if hit>=.50*side.sum():support.add(r.key)
        if union.sum()<.62*side.sum():return None
    return support


def _isolated(z,sides):
    """Two *enclosed*, distinct foreground components, not a local hole in a chair.

    Check outside the masks too. If either component could leave the observed
    neighborhood (or an image edge), we cannot rule out a measured return
    path outside a mask. A missing depth border is not an enclosed outline.
    """
    a,b=sides;H,W=z.shape
    yy,xx=np.nonzero(a|b);margin=int(np.clip(.4*max(np.ptp(xx),np.ptp(yy)),6,40))
    y0=max(0,int(yy.min())-margin);y1=min(H,int(yy.max())+margin+1)
    x0=max(0,int(xx.min())-margin);x1=min(W,int(xx.max())+margin+1)
    sl=np.s_[y0:y1,x0:x1];sub=z[sl];valid=g._valid(sub)
    lo,hi=np.percentile(z[a|b],[3,97])
    # Connectivity in a common foreground depth band is a conservative VETO,
    # not positive proof of one object. Keep handles, legs and support rails.
    band=valid&(sub>=lo-.06)&(sub<=hi+.06)
    n,cc=cv2.connectedComponents(band.astype(np.uint8),connectivity=4)
    which=[]
    for side in sides:
        counts=np.bincount(cc[side[sl]],minlength=n);counts[0]=0
        top=int(counts.argmax())
        if not top or counts[top]<.70*side.sum() or top in which:return False
        m=cc==top; which.append(top)
        if m[0,:].any() or m[-1,:].any() or m[:,0].any() or m[:,-1].any():return False
        # Require the visible contour to be determined mostly by measured
        # *background* rather than occluders or unknown range.
        rim=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&~m
        if (rim&valid&(sub>hi+.06)).sum()<.55*rim.sum():return False
    return True


def _same_witness(original,observed,T,later):
    projected,occ,free=g._project(g._transform(original,T),later)
    if projected.sum()<max(5,.40*len(original)) or free>max(1,.08*len(original)):return False
    # Both reobservations must lie on the *same* measurement footprint. One
    # sampled-cell tolerance accounts for rounding / resampling transects.
    near=lambda m:cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    return ((projected&near(observed)).sum()>=max(5,.48*projected.sum())
            and (observed&near(projected)).sum()>=max(5,.42*observed.sum()))


def verify(proposal,target,later):
    strict=g.verify(proposal,target,later)
    if strict!='ambiguous':return strict
    T=np.linalg.inv(later.T_local_camera)@target.T_local_camera
    z=later.depth_m
    sides=tuple(g._project(g._transform(g._xyz(target,m),T),later)[0] for m in proposal.sides)
    if (any(s.sum()<max(12,.35*seed.sum()) for s,seed in zip(sides,proposal.sides))
        or (sides[0]&sides[1]).sum()>.06*min(s.sum() for s in sides)):return 'ambiguous'
    base={r.key:r.feature for r in target.regions}
    desc=[base[k] for k in proposal.target_keys]
    regs=g._regions(later,Counter())
    supported=_arm_support(regs,desc*2 if len(desc)==1 else desc,sides)
    if supported is None:return 'ambiguous'
    gap=g._line_witness(z,*sides,'split')
    bridge=g._line_witness(z,*sides,'join',envelope=g._valid(z))
    if bridge is not None and g._competing(regs,bridge,supported,sides):bridge=None
    # Neither a smooth flush plane nor an occluder is a bridge. Nor can
    # differently shaped geometry at a different location confirm a prior.
    if bridge is not None and gap is not None:return 'ambiguous'
    if proposal.kind=='join':
        if gap is not None and _isolated(z,sides):return 'contradicted'
        if bridge is not None and _same_witness(proposal.witness_xyz,bridge,T,later):return 'confirmed'
    elif proposal.kind=='split':
        if bridge is not None:return 'contradicted'
        if (gap is not None and _isolated(z,sides)
            and _same_witness(proposal.witness_xyz,gap,T,later)):return 'confirmed'
    else:raise ValueError('Unknown peer edit')
    return 'ambiguous'
