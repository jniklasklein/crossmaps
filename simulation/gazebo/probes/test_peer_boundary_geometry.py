from collections import Counter

import numpy as np
import pytest

from peer_boundary_geometry import Frame, Region, propose, verify


K=np.array([[80.,0,45],[0,80.,30],[0,0,1.]])
I=np.eye(4)
D=np.array([1.,0.])


def fixture(kind,stage,shift=0,time=1,hidden=False,flat=False,other=None):
    """Analytic objects at known Z, independent later camera shifted 6 grid pixels."""
    h,w=70,100;z=np.full((h,w),2.,np.float32)
    x=np.arange(w)[None,:]+shift;y=np.arange(h)[:,None]
    hgt=(y>=20)&(y<=42)
    left=(x>=18)&(x<=33)&hgt;right=(x>=45)&(x<=60)&hgt
    middle=(x>33)&(x<45)&hgt;blob=left|right|middle
    z[left|right]=1.
    pose=I.copy();pose[0,3]=shift/80.
    if kind=='join':
        bump=.075*np.sin(np.pi*(x-33)/12)
        z[middle]=1. if flat else (1.+np.broadcast_to(bump,z.shape)[middle])
        if hidden:z[middle]=.65
    if stage=='single':regs=[Region('blob',blob,D)]
    elif stage=='split':regs=[Region('left',left,D),Region('right',right,D)]
    else:raise ValueError(stage)
    if other is not None:regs.append(Region('blocker',other,D))
    return Frame(time,z,K,pose,tuple(regs))


def test_split_equal_range_pots_requires_a_real_gap_and_later_distinct_view():
    a=fixture('split','single');b=fixture('split','split')
    stats=Counter();before=a.depth_m.copy()
    p,=propose(a,b,I,stats=stats)
    assert p.kind=='split' and p.target_keys==('blob',) and set(p.peer_keys)=={'left','right'}
    assert all(v.any() for v in p.sides) and not (p.sides[0]&p.sides[1]).any()
    assert (a.depth_m[p.witness]==2.).all() and stats['split_proposed']==1
    assert np.array_equal(before,a.depth_m)
    assert verify(p,a,fixture('split','split',time=2))=='not_independent'
    assert verify(p,a,fixture('split','split',shift=6,time=1))=='not_independent'
    assert verify(p,a,fixture('split','split',shift=6,time=2))=='confirmed'
    assert verify(p,a,fixture('join','single',shift=6,time=2))=='contradicted'
    assert not propose(fixture('join','single',flat=True),b,I)  # receiver disagrees
    assert not propose(a,fixture('join','split',flat=True),I)    # peer seam only


def test_projections_are_depth_checked_and_dino_is_only_a_shortlist():
    a=fixture('split','single');b=fixture('split','split');p,=propose(a,b,I)
    T=I.copy();T[2,3]=.50
    assert not propose(a,b,T)
    reg=b.regions[-1]
    b=Frame(1,b.depth_m,K,I,(b.regions[0],Region('right',reg.mask,np.array([0.,1.]))))
    assert not propose(a,b,I)
    later=fixture('split','split',shift=6,time=2);later.depth_m[:]=.6
    assert verify(p,a,later)=='unobserved'
    with pytest.raises(ValueError):propose(a,b,I*2)


def test_join_requires_real_connector_and_allows_its_seed_witness_to_be_occluded():
    a=fixture('join','split',hidden=True);b=fixture('join','single')
    p,=propose(a,b,I)
    assert p.kind=='join' and p.evidence['receiver_occluded']>=10
    assert not p.witness.any() and len(p.witness_xyz)>=10
    later=fixture('join','single',shift=6,time=3)
    assert verify(p,a,later)=='confirmed'
    assert verify(p,a,fixture('split','split',shift=6,time=3))=='contradicted'
    # A missing mask or a stationary repeat cannot certify the peer's bridge.
    assert verify(p,a,fixture('join','single',time=3))=='not_independent'
    assert verify(p,a,fixture('join','split',shift=6,time=3))!='confirmed'
    assert verify(p,a,fixture('join','single',shift=6,time=3,hidden=True))!='confirmed'
    assert verify(p,a,fixture('join','single',shift=6,time=3,flat=True))!='confirmed'


def test_join_abstains_on_coplanar_neighbors_free_space_missing_depth_and_competing_bridge():
    a=fixture('join','split');b=fixture('join','single')
    assert not propose(a,fixture('join','single',flat=True),I)
    assert not propose(fixture('split','split'),b,I)
    # Third foreground mask actually owns the connecting surface.
    mask=np.zeros(a.depth_m.shape,bool);mask[20:43,34:45]=True
    assert not propose(fixture('join','split',other=mask),b,I)
    assert not propose(a,fixture('join','single',other=mask),I)
    b.depth_m[20:43,34:45]=np.nan
    assert not propose(a,b,I)


def test_receivers_missing_seed_depth_is_unknown_not_free_confirmation():
    a=fixture('join','split');b=fixture('join','single')
    a.depth_m[20:43,34:45]=np.nan
    assert not propose(a,b,I)


def test_split_vetoes_a_real_foreground_bridge_around_the_gap_and_contested_peer_arms():
    a=fixture('split','single');b=fixture('split','split')
    a.depth_m[20:22,34:45]=1.  # e.g. two legs joined by an observed rail
    assert not propose(a,b,I)
    a=fixture('split','single')
    alt=np.zeros(a.depth_m.shape,bool);alt[20:43,10:26]=True
    b=fixture('split','split',other=alt)
    assert not propose(a,b,I)
