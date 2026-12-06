import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from shadow_repeatable_surface_gate import cloud,physical,predict_arms


def fixture(size=.2,offset=0.,color=70):
    p=np.mgrid[-size:size:.025,-size:size:.025].reshape(2,-1).T
    p=np.column_stack((p,np.ones(len(p))))+[offset,0.,0.]
    return cloud([p],[np.full_like(p,color)])


def test_surface_gate_needs_both_containment_and_actual_physical_contact():
    a=fixture()
    assert physical(a,a)==(True,True)
    assert physical(a,fixture(size=.65))==(False,False)  # small book on a shelf
    assert physical(a,fixture(offset=.43))==(True,False)  # two neighboring like-colored objects
    assert physical(a,fixture(color=160))==(True,False)
    assert physical(a,None)==(False,False)


def test_missing_aligned_rover_never_predicts_a_shared_instance():
    from types import SimpleNamespace
    b=SimpleNamespace(submaps={'sa':{'aligned':True},'sb':{'aligned':False}})
    fs=[dict(robot_id='a',submap_id='sa'),dict(robot_id='b',submap_id='sb')]
    for frames in ([],fs):
        assert all(not edges for edges in predict_arms(b,frames).values())
