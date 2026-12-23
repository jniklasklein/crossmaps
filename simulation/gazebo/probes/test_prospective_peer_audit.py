import numpy as np

from prospective_peer_audit import chronological, endpoint, judge


def row(a,b,x,left=None,right=None):
    p=np.eye(4);p[0,3]=x
    return dict(paths=[f'rover_a/{a}.npz',f'rover_b/{b}.npz'],poses=[p,np.eye(4)],
                votes=[{} if left is None else left, {} if right is None else right])


def test_test_population_is_decided_without_matching_and_requires_separate_future_view():
    yes=({'aa':'bb'},{'bb':'aa'})
    events=[row(10,12,0,*yes),row(13,14,.01,*yes),row(20,21,.2,*yes),
            row(10,25,.5),row(28,15,.5),row(24,22,.20),row(25,26,.4),
            row(27,30,.5,{'aa':'other'},{}),row(32,34,.5,*yes)]
    result=chronological(events[::-1])
    assert len(result)==1
    c=result[0]
    assert c['training']==[events[0]['paths'],events[2]['paths']]
    assert [t['paths'] for t in c['tests']]==[e['paths'] for e in events[-3:]]
    assert [t['prediction'] for t in c['tests']]==['no_reciprocal_support','different_vote','reciprocal_same']


def test_undecided_or_no_later_view_is_not_a_confirmed_third_success():
    yes=({'a':'b'},{'b':'a'})
    assert not chronological([row(1,1,0,*yes),row(1,2,.4,*yes),row(3,3,.6,{'a':'b'}, {})])
    c=chronological([row(1,1,0,*yes),row(2,2,.4,*yes)])
    assert len(c)==1 and not c[0]['tests']


def test_truth_missing_local_id_different_from_no_visibility_or_contradiction():
    gt=np.full(16,3);own=np.ones(16,int)
    assert endpoint(gt,own,[],'1')==(3,'named')
    assert endpoint(gt,own,[],'object:local:5')==(None,'absent')
    gt[:8]=0
    assert endpoint(gt,own,['object:local:5'],'object:local:5')==(None,'impure_or_insufficient')
    assert judge(3,[3,None],['named','absent'],[12,15])=='visible_missing_frozen_local_id'
    assert judge(3,[3,None],['named','absent'],[12,11])=='target_below_visibility_threshold'
    assert judge(3,[3,7],['named','named'],[12,15])=='visible_id_on_wrong_object'
