from dataclasses import replace

import numpy as np
import pytest

from peer_boundary_geometry import Region,propose,verify as strict
from peer_boundary_witness import verify
from test_peer_boundary_geometry import fixture,I


def example(kind):
    seed_stage='single' if kind=='split' else 'split'
    other='split' if kind=='split' else 'single'
    a=fixture(kind,seed_stage);p,=propose(a,fixture(kind,other),I)
    return a,p,fixture(kind,seed_stage,shift=6,time=3)


@pytest.mark.parametrize('kind',['split','join'])
def test_persistent_missegmentation_can_be_confirmed_by_same_physical_boundary(kind):
    target,p,later=example(kind)
    assert strict(p,target,later)=='ambiguous'
    assert verify(p,target,later)=='confirmed'
    assert verify(p,target,target)=='not_independent'
    assert verify(p,target,replace(later,regions=()))!='confirmed'
    unalike=tuple(Region(r.key,r.mask,np.array([0.,1.])) for r in later.regions)
    assert verify(p,target,replace(later,regions=unalike))!='confirmed'


@pytest.mark.parametrize('kind',['split','join'])
def test_adjacent_similar_shape_is_not_the_specific_seed_witness(kind):
    a,p,later=example(kind);q=replace(p,witness_xyz=p.witness_xyz+np.array([.50,0.,0.]))
    assert verify(q,a,later)!='confirmed'


def test_one_connected_object_around_aperture_cannot_be_split():
    a,p,later=example('split')
    # Measured rail lies just OUTSIDE the seed silhouette's upper boundary,
    # joining its two legs. The validator must not evaluate masks in isolation.
    later.depth_m[18:21,12:55]=1.
    assert strict(p,a,later)=='ambiguous'
    assert verify(p,a,later)!='confirmed'
    # Remove the rail, but remove depth on the exterior border. No longer
    # possible to certify an enclosed object at one side.
    a,p,later=example('split')
    later.depth_m[19:44,11]=0;later.depth_m[19,12:28]=0;later.depth_m[43,12:28]=0
    assert verify(p,a,later)!='confirmed'


def test_junction_requires_nonflat_reobserved_bridge_and_no_third_competitor():
    a,p,_=example('join')
    for opts in ({'hidden':True},{'flat':True}):
        assert verify(p,a,fixture('join','split',shift=6,time=3,**opts))!='confirmed'
    blocker=np.zeros(a.depth_m.shape,bool);blocker[20:43,28:39]=True
    later=fixture('join','split',shift=6,time=3,other=blocker)
    assert verify(p,a,later)!='confirmed'


def test_direct_geometric_contradiction_wins_over_the_unchanged_wrong_masks():
    a,p,_=example('join')
    separated=fixture('split','single',shift=6,time=3)
    assert strict(p,a,separated)=='ambiguous' and verify(p,a,separated)=='contradicted'
    a,p,_=example('split')
    connected=fixture('join','split',shift=6,time=3)
    assert strict(p,a,connected)=='ambiguous' and verify(p,a,connected)=='contradicted'
