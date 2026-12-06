from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from compare_owner_cues import predict, grade, owners


def obs(pos, feature):
    return np.array([pos,0,0]), np.array(feature,dtype=float)


def test_both_controls_share_gate_but_dino_can_disambiguate():
    # Similar but different appearances can avert a nearby false positive;
    # perfect appearance can never bridge the spatial search radius.
    a={'left':obs(0,[1,0])};b={'near':obs(.04,[0,1]),'right':obs(.06,[1,0]),'far':obs(.51,[1,0])}
    scored,candidates=predict(a,b)
    assert candidates=={('left','near'),('left','right')}
    assert scored=={'geometry':{('left','near')},'geometry_dino':{('left','right')}}


def test_ties_abstain_instead_of_breaking_by_source_id_order():
    a={'one':obs(.01,[1,0]), 'two':obs(-.01,[1,0])}
    scored,_=predict(a,{'other':obs(0,[1,0])})
    assert not any(scored.values())


def test_visibility_includes_unsupported_and_wrong_ids_are_not_success():
    counts=grade({('a','b'),('a','c'),('a','d')},{'a':'pot0','b':'pot0','c':'pot1'},{'pot0','pot1'})
    assert counts['judged_precision']==.5 and counts['visible_recall']==.5
    assert counts['mixed_or_unscored']==1


def test_a_repeated_mask_is_not_two_distinct_owner_observations():
    from types import SimpleNamespace
    sm={'s':{'T_world_submap':np.eye(4),'aligned':True}}
    f=dict(submap_id='s',T_submap_camera=np.eye(4),feature_space_id='dino',session_id='session',
           surfaces=[dict(entity_id='1',points_camera=np.array([[0,0,.5]]),dino=np.array([1,0]))]*4)
    roster=owners(SimpleNamespace(submaps=sm),[dict(f,robot_id='a'),dict(f,robot_id='b')])
    assert roster=={'a':{},'b':{}}


def test_capture_splits_are_disjoint_and_source_balanced():
    from shadow_repeatable_owner_cues import split,consensus
    frames=[dict(robot_id=r,session_id='s',id=i) for i,r in enumerate(['a','a','b','a','b'])]
    parts=split(frames)
    assert [[f['id'] for f in fs] for fs in parts]==[[0,2,3],[1,4]]
    base={'a':{'x':obs(0,[1,0])},'b':{'y':obs(0,[1,0])}}
    poor={'a':base['a'],'b':{'y':obs(.75,[1,0])}}
    assert consensus(base,[base,base],'a','b')==({('x','y')},{('x','y')})
    assert consensus(base,[base,poor],'a','b')==({('x','y')},set())
