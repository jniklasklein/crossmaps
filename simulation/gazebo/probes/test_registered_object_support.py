import numpy as np

from registered_object_support import corroborates, directed, unseen_witnesses, target_funnel


def frame(owners, depth):
    return owners, [], depth, np.array([[10.,0.,6.],[0.,10.,4.],[0.,0.,1.]]), 1, np.eye(4)


def test_registered_depth_support_and_rival_abstention():
    depth=np.ones((10,12))
    a=np.ones(depth.shape,int)
    b=np.full(depth.shape,4)
    assert directed(frame(a,depth),frame(b,depth),np.eye(4))=={1:4}
    b[:,6:]=5
    assert not directed(frame(a,depth),frame(b,depth),np.eye(4))
    b[:]=4
    assert not directed(frame(a,depth),frame(b,.6*depth),np.eye(4))
    b[:,:8]=-1
    assert not directed(frame(a,depth),frame(b,depth),np.eye(4))


def test_corroboration_requires_two_camera_pairs_and_a_viewpoint_change():
    p=np.eye(4); q=p.copy();q[0,3]=.1
    event=('a/1','b/1',p,p)
    assert not corroborates(event,('a/2','b/2',p,p))
    assert not corroborates(event,('a/2','b/1',q,p))
    assert corroborates(event,('a/2','b/2',q,p))
    t=q.copy();t[0,3]=.3
    three=[event,('a/2','b/2',q,p),('a/3','b/3',t,p)]
    assert len(unseen_witnesses(three))==3
    three[2]=('a/3','b/2',t,p)
    assert not unseen_witnesses(three)


def test_positive_edges_do_not_define_the_visibility_denominator():
    pairs=[('a/1','b/1'),('a/1','b/2'),('a/2','b/2'),('a/2','b/3')]
    visible={s:{'crate','pot'} for pair in pairs for s in pair}
    pure={s:visible[s].copy() for s in visible};pure['a/2'].remove('crate')
    ev=[dict(a='E1',b='E2',at=[pairs[0],pairs[1]])]
    r=target_funnel(pairs,visible,pure,ev,lambda *args:'crate')
    assert r['crate']==dict(visible_pairs=4,both_pure_owner_pairs=2,reciprocal_pure_pairs=2,
        distinct_visible_a_b=[2,3],distinct_pure_owner_a_b=[1,3],distinct_reciprocal_a_b=[1,2])
    assert r['pot']['both_pure_owner_pairs']==4 and not r['pot']['reciprocal_pure_pairs']
