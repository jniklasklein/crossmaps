"""The diagnostic must not manufacture contacts with duplicate measurements."""
from pathlib import Path

import numpy as np


def test_mutual_contacts_transform_without_pooling_over_segment_splits(monkeypatch):
    root=Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root/'simulation/gazebo/probes'))
    monkeypatch.syspath_prepend(str(root/'crossmaps_dino_experimental'))
    from score_fixture_patch_supply import max_contacts

    left=np.array([[0.,0.,1.],[.1,0.,1.],[.2,0.,1.]])
    shift=np.eye(4);shift[0,3]=1.
    right=left+[1.,0.,0.]
    assert max_contacts([left],[right],np.eye(4))==0
    assert max_contacts([left],[right],shift)==3
    assert max_contacts([left[:2],left[2:]],[right],shift)==2
    assert max_contacts([left[[0,0]]],[right],shift)==1
    assert max_contacts([],[],shift)==0
