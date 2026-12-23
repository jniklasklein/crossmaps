from collections import Counter

import numpy as np
import pytest

from benchmark_revisable_parts import channel_raster, check_revision, leave_capture_out


def test_native_supersession_is_scoped_to_negative_sources():
    raw=np.array([[1,-3,-4,-1,0]],np.int16)
    labels=('crate','old-fragment','frag', 'new')
    revised=np.array([[1,2,4,4,0]],np.int16)
    assert check_revision(raw,labels,raw,labels,revised,labels)==dict(tentative_confirmed=1,tentative_reassigned=1,blank_to_owned=1)
    wrong=revised.copy();wrong[0,0]=2
    with pytest.raises(ValueError):check_revision(raw,labels,raw,labels,wrong,labels)
    wrong=revised.copy();wrong[0,1]=-4
    with pytest.raises(ValueError):check_revision(raw,labels,raw,labels,wrong,labels)
    c=raw.copy();c[0,3]=3
    with pytest.raises(ValueError):check_revision(raw,labels,c,labels,revised,labels)


def test_blank_frames_cannot_substitute_fabricated_purity():
    here=Counter({1:250})
    assert leave_capture_out(here,here) is None
    assert leave_capture_out(here+Counter({1:8}),here) is None
    assert leave_capture_out(here+Counter({2:17,0:15}),here) is None
    assert leave_capture_out(here+Counter({2:23,0:2}),here)==2


def test_channel_ablation_keeps_the_other_sources_original_sign_and_identity():
    c=np.array([[1,-3,-1,0]],np.int16)
    b=np.array([[1,2,2,3]],np.int16);nm=('a','b','c')
    assert channel_raster(c,nm,b,nm,True).tolist()==[[1,2,-1,0]]
    assert channel_raster(c,nm,b,nm,False).tolist()==[[1,-3,2,3]]
