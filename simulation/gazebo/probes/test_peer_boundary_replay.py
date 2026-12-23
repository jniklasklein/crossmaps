import numpy as np
import pytest

from peer_boundary_replay import exclusive,later_window,previous_local,token_indices,verdict,wrong_transform


def test_no_future_reference_or_same_pose_and_no_verification_before_both_views():
    rows=['a/%s.npz'%v for v in (1,2,3,4,5)]
    pose=lambda p: np.eye(4) if p!=rows[0] else np.array([[1.,0,0,.2],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    assert previous_local(rows,rows[2],pose)==rows[0]
    assert later_window(rows,rows[1],'b/3.npz')==rows[3:]
    assert verdict(['confirmed','unobserved','contradicted'])=='withdrawn'
    assert verdict(['ambiguous','not_independent'])=='pending'


def test_no_vote_from_duplicate_peers_or_competing_changes():
    s=dict(kind='split',target_keys=['a'],evidence_sha256='1',state='confirmed')
    assert exclusive([s,s])==[s]
    assert exclusive([s,dict(s,state='withdrawn')])==[]
    assert exclusive([s,dict(s,evidence_sha256='2')])==[]
    assert exclusive([s,dict(s,kind='join',target_keys=['a','b'])])==[]


def test_descriptor_grid_respects_letterbox_and_wrong_geometry_is_rigid():
    m=dict(orig_h=2,orig_w=4,scale_x=1.,scale_y=1.,offset_x=0,offset_y=1,patch_size=1)
    assert np.array_equal(token_indices(m,(2,4),1,(4,4)),np.arange(4,12).reshape(2,4))
    with pytest.raises(ValueError):token_indices(m,(2,3),1,(4,4))
    t=wrong_transform(np.eye(4));assert np.isclose(np.linalg.det(t[:3,:3]),1) and np.linalg.norm(t[:3,3])>.8
