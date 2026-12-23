import numpy as np
import pytest

from peer_boundary_challenge import inject
from peer_boundary_geometry import Frame,Region


def frame():
    z=np.full((64,96),1.6,np.float32); regs=[]
    for i,(y,x,w) in enumerate(((15,14,14),(15,32,14),(35,70,12))):
        m=np.zeros(z.shape,bool);m[y:y+13,x:x+w]=True
        z[m]=1.+.01*i
        regs.append(Region('mask:'+str(i),m,np.array([1.,.04*i],np.float32)))
    k=np.array([[90.,0.,48],[0.,90.,32],[0.,0.,1.]])
    return Frame(123,z,k,np.eye(4),tuple(regs))


def test_under_merges_disjoint_measured_target_proposals_only_and_retains_others():
    orig=frame();z=orig.depth_m
    z[19,29]=0. # Never invent a depth observation, even inside injected blob.
    before=[r.mask.copy() for r in orig.regions]
    new=inject(orig,'under')
    assert new.depth_m is z and new.T_local_camera is orig.T_local_camera
    assert tuple(r.key for r in new.regions)==('fault:under:0:mask:0+mask:1','mask:2')
    blob=new.regions[0].mask
    assert (blob[before[0]]).all() and (blob[before[1]]).all()
    assert not blob[19,29] and blob[20,29]
    assert all(np.array_equal(r.mask,b) for r,b in zip(orig.regions,before))
    assert orig.regions[2] is new.regions[1]
    v=orig.regions[0].feature+orig.regions[1].feature/np.linalg.norm(orig.regions[1].feature)
    assert np.allclose(new.regions[0].feature,v/np.linalg.norm(v))
    assert not np.shares_memory(blob,orig.regions[0].mask)


def test_over_removes_a_five_sample_seam_from_compact_regions_without_changing_descriptors():
    orig=frame();new=inject(orig,'over')
    assert len(new.regions)==6 and all(r.key.startswith('fault:over:') for r in new.regions)
    for a,b in zip(new.regions[::2],new.regions[1::2]):
        assert a.key[:-1]==b.key[:-1] and a.feature is b.feature
        old=next(r for r in orig.regions if r.feature is a.feature)
        assert not (a.mask&b.mask).any() and not ((a.mask|b.mask)&~old.mask).any()
        y,x=np.nonzero(old.mask&~(a.mask|b.mask))
        assert min(len(np.unique(y)),len(np.unique(x)))==5


@pytest.mark.parametrize('challenge',['under','over'])
def test_generation_is_deterministic_and_does_not_depend_on_list_order(challenge):
    a=frame();b=Frame(a.stamp_ns,a.depth_m,a.K,a.T_local_camera,tuple(reversed(a.regions)))
    aa,bb=inject(a,challenge),inject(b,challenge)
    pa={r.key:r for r in aa.regions};pb={r.key:r for r in bb.regions}
    assert pa.keys()==pb.keys()
    for k in pa:assert np.array_equal(pa[k].mask,pb[k].mask)
    with pytest.raises(ValueError):inject(aa,challenge)


def test_bad_or_missing_measurement_not_replaced():
    f=frame()
    assert inject(Frame(f.stamp_ns,np.zeros_like(f.depth_m),f.K,f.T_local_camera,f.regions),'under') is None
    assert inject(Frame(f.stamp_ns,f.depth_m,f.K,f.T_local_camera,()),'over') is None
    assert inject(f,'none') is f
    with pytest.raises(ValueError):inject(f,'bogus')
