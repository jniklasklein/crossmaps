import json
import numpy as np
import pytest

from replay_local_parents import remap_positive, view_score


def test_aliases_are_simultaneous_and_scope_preserves_uncertain_and_unobserved():
    raw=np.array([[1,1,-1,0,2,3]],np.int16)
    a,b=raw==1,raw==2; a[0,1]=False
    result,names=remap_positive(raw,(),{'1':'2','2':'3','3':'1'},{'1':a,'2':b})
    assert names==('1','2','3')
    assert result.tolist()==[[2,1,-1,0,3,3]]
    assert raw.tolist()==[[1,1,-1,0,2,3]]
    with pytest.raises(ValueError):remap_positive(raw,(),{'1':'2'},{'1':np.ones((8,8),bool)})


def test_unowned_frame_remains_in_changed_view_denominator(tmp_path):
    root=tmp_path/'clip'; arm=tmp_path/'native'; robot='rover_a'
    (root/'evaluation'/robot).mkdir(parents=True)
    (arm/'rasters'/robot).mkdir(parents=True)
    rows=[]; poses=(0,.15,.15,.3)
    for i,x in enumerate(poses):
        rel=f'{robot}/{i}.npz'; rows.append(dict(path=rel,stamp_ns=i))
        pose=np.eye(4);pose[0,3]=x
        np.savez(root/'evaluation'/rel,labels=np.ones((4,4),int),T_world_camera=pose)
        name=('a','b','b','')[i]
        np.savez(arm/'rasters'/rel,owners=np.full((4,4),int(bool(name))),local_ids=[name])
    m=dict(evaluation={'instances':{'1':'shelf'}},robots={'rover_a':rows,'rover_b':[]})
    (root/'manifest.json').write_text(json.dumps(m))
    result=view_score(root,{'control':arm})['control']
    assert result['transitions']['changed_view']=={'different_clean_id':1,'unscored_ownership':1,'total':2}
    assert result['transitions']['near_stationary']=={'same_clean_id':1,'total':1}
    assert result['different_clean_id_changed_view_rover_objects']==[[robot,'shelf']]
