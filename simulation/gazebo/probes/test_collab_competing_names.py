import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_competing_names import arbitrate
from collab_object_recovery import _View


K=np.array([[100.,0.,32.],[0.,100.,32.],[0.,0.,1.]])
PALETTE=('incumbent','rival','occluder')


def fixture(gap=.70):
    base=np.zeros((64,64),np.int32)
    z=np.full(base.shape,3.,np.float32)
    top=np.s_[12:23,24:38];middle=np.s_[23:29,24:38];bottom=np.s_[29:37,24:38]
    z[top]=1.;z[bottom]=1.;z[middle]=gap
    base[bottom]=1;base[middle]=3;base[top]=-1
    proposed=base.copy();proposed[top]=2
    return base,proposed,z


def witness(x,stamp,*,label='incumbent',missing=False):
    pose=np.eye(4);pose[0,3]=x/100.
    # Earlier camera actually measured the uninterrupted patch. A cut through
    # this depth map must invalidate the bridge, even if both endpoints match.
    d=np.ones((25,14),np.float32)
    if missing:d[11:17]=0
    return SimpleNamespace(anchor=label,stamp=stamp,
        view=_View(np.zeros(3),np.zeros((1,3)),.25,np.ones(1),d,24-x,12,K,pose,label))


def run(frames=(),gap=.70,rot=False):
    c,b,z=fixture(gap)
    if rot:c,b,z=(np.rot90(a).copy() for a in (c,b,z))
    frozen=[x.copy() for x in (c,b,z)]
    out,n,events=arbitrate(c,PALETTE,b,PALETTE,z,K,np.eye(4),frames,10)
    assert all(np.array_equal(x,y,equal_nan=True) for x,y in zip((c,b,z),frozen))
    assert n==PALETTE and np.array_equal(out[c>0],c[c>0])
    return c,b,out,events


@pytest.mark.parametrize('rot',[False,True])
def test_occlusion_leaves_two_names_tentative_without_extending_either(rot):
    c,_,out,events=run(rot=rot)
    assert np.array_equal(c,out)
    assert len(events)==1 and events[0]['competitors']==['incumbent']
    assert events[0]['proposed']=='rival' and events[0]['outcome']=='unresolved_occlusion'


@pytest.mark.parametrize('gap',[0.,float('nan'),2.0])
def test_missing_or_distant_depth_is_not_foreground_competition(gap):
    _,b,out,events=run(gap=gap)
    assert np.array_equal(out,b) and not events


@pytest.mark.parametrize('shots',[
    [witness(8,1)],
    [witness(8,1),witness(8,2)],                 # duplicate pose
    [witness(8,1),witness(-8,2,missing=True)],  # missing middle
    [witness(8,1),witness(-8,2,label='rival')], # disagreeing anchors
])
def test_cannot_join_from_one_witness_or_disconnected_or_disagreeing_past(shots):
    c,_,out,events=run(shots)
    assert np.array_equal(c,out) and not events[0]['resolved_sites']


def test_two_independent_measured_bridges_resolve_only_proposed_current_sites():
    c,b,out,events=run([witness(8,1),witness(-8,2)])
    assert np.all(out[(c<=0)&(b==2)]==1)
    assert np.array_equal(out[b!=2],c[b!=2])  # including the independent foreground
    e,=events
    assert e['confirmed_sources']==[1,2] and e['resolved_sites']==154
    assert e['outcome']=='independent_surface_bridge'
