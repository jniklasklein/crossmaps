from copy import deepcopy

import numpy as np

from collab_backend import identifier
from collab_surface_correspondence import surface_correspondences


def fixture():
    xx,yy=np.meshgrid(np.arange(5)*.025-.14,np.arange(4)*.027-.03)
    obj=np.c_[xx.flatten(),yy.flatten(),np.ones(xx.size)].astype(np.float32)
    neighbor=obj + [.43,0,0]
    poses={}; sessions={'a':'sa','b':'sb'};frames=[]
    for r,s in sessions.items():
        for i,x in enumerate((0,.1)):
            sid='3' if r=='a' else '8';T=np.eye(4);T[0,3]=x
            def surface(sid,p,parent):
                return dict(local_id=sid,entity_id=parent,quality=.9,dino=np.array([1.,0.]),points_camera=p-[x,0,0])
            # B is unowned; A's raw surface contaminates a second physical object.
            # The new relation can only describe the twenty common measured points.
            raws=[surface(sid,np.vstack([obj,neighbor]) if r=='a' else obj,'mixed' if r=='a' else None)]
            f=dict(id=r+str(i),robot_id=r,session_id=s,stamp_ns=i+1,rgb=np.full((64,80,3),100,np.uint8),
                   depth=np.ones((64,80)),K=np.array([[65.,0,40],[0,65.,32],[0,0,1.]]),T_local_camera=T,
                   surfaces=raws,feature_space_id='test')
            frames.append(f);poses[f['id']]=T
    return frames,poses,sessions


def test_true_partial_overlap_is_scoped_to_repeat_measurements_even_without_parent():
    fs,ps,ss=fixture()
    result=surface_correspondences(fs,ps,ss)
    row,=result['relations'];assert row['type']=='same_measured_patch'
    assert [e['segment_id'] for e in row['endpoints']]==['3','8']
    for w in row['witnesses']:
        assert w['parent_local_ids']==['mixed',None]
        assert set(w['support_indices'][0])==set(range(20)) and len(w['support_indices'][1])==20
    assert all(f['surfaces'][0]['entity_id'] in ('mixed',None) for f in fs)
    assert surface_correspondences(fs[::-1],ps,ss)==result


def test_single_or_stationary_capture_cannot_certify_even_perfect_match():
    fs,ps,ss=fixture()
    assert not surface_correspondences(fs[:1]+fs[2:],ps,ss)['relations']
    for f in fs:f['T_local_camera']=np.eye(4)
    assert not surface_correspondences(fs,ps,ss)['relations']


def test_distinct_session_alignment_depth_and_operator_vetoes():
    for variant in ('stale','withdrawal','occluded','unlink','shadow','repeat_stamp','feature_space','operators_rejected_poses'):
        fs,ps,ss=fixture();kw={}
        if variant=='stale':ss['a']='replacement'
        if variant=='withdrawal':ps.pop('b1')
        if variant=='occluded':
            for f in fs[2:]:f['depth'][:]=.45
        if variant=='unlink':
            for f in fs[2:]:f['surfaces'][0]['entity_id']='other'
            ids=sorted([identifier('entity','a','sa','mixed'),identifier('entity','b','sb','other')])
            kw['excluded']={identifier('entity_link',*ids)}
        if variant=='shadow':kw['enabled']=False
        if variant=='repeat_stamp':
            for f in fs:f['stamp_ns']=1
        if variant=='feature_space':fs[2]['feature_space_id']='elsewhere'
        if variant=='operators_rejected_poses':
            kw['factors']=[dict(kind='loop',source_frame=a['id'],target_frame=b['id'],operator_decision='reject',
                                active=False) for a in fs[:2] for b in fs[2:]]
        assert not surface_correspondences(fs,ps,ss,**kw)['relations'],variant


def test_neighbor_not_shared_from_dino_or_a_competing_overlapping_surface():
    fs,ps,ss=fixture()
    for f in fs[2:]:
        f['surfaces'].append(dict(f['surfaces'][0],local_id='9'))  # identical-looking rival including common patch
    assert not surface_correspondences(fs,ps,ss)['relations']
    for f in fs[2:]:
        f['surfaces'].pop()
        f['surfaces'][0]['points_camera']+=[.23,0,0]  # adjacent unsupported object
    assert not surface_correspondences(fs,ps,ss)['relations']


def test_follow_patch_after_owner_change_reprojects_both_witnesses_and_respects_unlink():
    fs,ps,ss=fixture()
    for f in fs[2:]:f['surfaces'][0]['entity_id']='old_b'
    new=deepcopy(fs[0]);new.update(id='a2',stamp_ns=3)
    new['surfaces'][0].update(local_id='37',entity_id='new_a')
    fs.append(new);ps['a2']=ps['a0']
    row,=surface_correspondences(fs,ps,ss)['relations'];obs,=row['reobservations']
    assert obs==dict(frame='a2',robot_id='a',session_id='sa',segment_id='37',
                    parent_local_id='new_a',support_indices=list(range(20)))
    # Source-role change (but identical geometry) must not bypass a user unlink.
    ids=sorted([identifier('entity','a','sa','new_a'),identifier('entity','b','sb','old_b')])
    assert not surface_correspondences(fs,ps,ss,excluded={identifier('entity_link',*ids)})['relations']
    # Identical descriptors in a neighboring object are not enough after a gap.
    new['surfaces'][0]['points_camera']+=np.array([.50,0,0])
    row,=surface_correspondences(fs,ps,ss)['relations'];assert not row['reobservations']


def test_two_ids_cannot_claim_same_native_pixels_even_under_different_raw_handles():
    from collab_surface_correspondence import _seed_claims, _observations
    fs,_,_=fixture();frames={f['id']:f for f in fs}
    for f in fs:
        f['surfaces'].append(dict(f['surfaces'][0],local_id='99'))
    bank={f['id']:_observations(f) for f in fs}
    rows=[dict(id=x,endpoints=[dict(segment_id=s) for s in pair],
         witnesses=[dict(frames=['a0','b0'],support_indices=[[1,2],[9,4]])])
         for x,pair in [('one',['3','8']),('other',['99','99'])]]
    retained,claims=_seed_claims(frames,rows,bank)
    assert retained==[] and any(v=={'one','other'} for v in claims.values())
    rows[1]['witnesses'][0]['support_indices']=[[12,14],[16,19]]
    retained,claims=_seed_claims(frames,rows,bank)
    assert retained==rows and all(len(v)==1 for v in claims.values())
