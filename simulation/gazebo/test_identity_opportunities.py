from collections import Counter
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).parent/'probes'))
from score_identity_opportunities import score


def event(t,r,objects,member=None,name=None,changes=()):
    return t,r,set(objects),{name} if name else set(),({member:(Counter({name:10}),10)} if member else {}),changes


def test_missed_and_late_objects_stay_in_denominator_and_floor_separate():
    seen=['crate','pot','architecture/floor/main']
    out=score([event(0,'A',seen,'a','crate',[('a','s')]),event(8,'B',seen),
               event(13,'B',seen,'b','crate',[('b','s')]),event(15,'A',['only_a']),
               event(40,'B',[])])
    assert out['all']['visible_on_both']==3 and out['all']['correct_shared_id_seen_on_both']==1
    assert out['all']['at_30s']==dict(observable=3,success=1)
    assert out['furnishings']['median_s_among_successes_only']==5
    assert out['architecture']['not_observed_before_cutoff']==1


def test_revoked_owner_and_neighbor_with_same_id_cannot_satisfy_same_object():
    items=['pot0','pot1']
    e=[event(0,'A',items,'a','pot0',[('a','s')]),event(1,'B',items,'b','pot1',[('b','s')]),
       event(9,'B',items,'c','pot0',[('a',None),('c','s')])]
    assert score(e)['all']['correct_shared_id_seen_on_both']==0
    assert score(e+[event(11,'A',items,'a','pot0',[('a','s')])])['furnishings']['median_s_among_successes_only']==10
    assert score(e)['all']['at_30s']['observable']==0
    with pytest.raises(ValueError):score([e[1],e[0]])
