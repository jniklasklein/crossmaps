"""A shadow parent may dispute individual wrong pixels, never the whole native ID."""
import numpy as np

from probes.occlusion_owner_conflicts import withheld_native


def fixture(*, occlude=False, same_color=False):
    K=np.array([[100.,0,48],[0,100,32],[0,0,1.]])
    core=np.array([(x,y) for x in (72,75,78,81,84) for y in (22,26,30,34)])
    patch=np.array([(x,y) for x in (38,42,46) for y in (28,31,34)])
    pixels=np.vstack((patch[[1,4]],core))
    xyz=np.column_stack(((pixels[:,0]-48)/100,(pixels[:,1]-32)/100,np.ones(len(pixels)))).astype('float32')
    frames=[];witnesses=[]
    for i,offset in enumerate((0,12)):
        T=np.eye(4);T[0,3]=offset/100
        uv=patch-[offset,0]
        im=np.full((60,96,3),[22,90,42],np.uint8)
        im[uv[:,1],uv[:,0]]=[22,90,42] if same_color else [35,78,165]
        z=np.ones(im.shape[:2],np.float32)
        if occlude and i:z[uv[:,1],uv[:,0]]=.76
        f=dict(id=str(i),source_id='A_1',T_local_camera=T,K=K,rgb=im,depth=z,surfaces=[])
        witnesses.append(dict(frame=str(i),uv={'a':uv[:4],'b':uv[4:]}))
        frames.append(f)
    frames[0]['surfaces']=[dict(local_id='seg1',entity_id=60,points_camera=xyz)]
    return frames,[dict(source_id='A_1',witnesses=witnesses)]


def test_dispute_keeps_native_identity_and_nonconflicting_samples():
    fs,ps=fixture()
    narrowed,events=withheld_native(fs,ps,lambda a,b:a['id']!=b['id'])
    assert len(events)==1 and len(events[0]['points'])==2
    assert narrowed[0]['surfaces'][0]['entity_id']==60
    assert np.array_equal(narrowed[0]['surfaces'][0]['points_camera'],fs[0]['surfaces'][0]['points_camera'][2:])
    assert fs[0]['surfaces'][0]['points_camera'].shape==(22,3)


def test_never_carve_without_independent_visible_evidence_or_distinct_core():
    for opts,independent in (({},False),({'occlude':True},True),({'same_color':True},True)):
        fs,ps=fixture(**opts)
        rows,events=withheld_native(fs,ps,lambda a,b:independent)
        assert not events and rows[0]['surfaces'][0] is fs[0]['surfaces'][0]


def test_sibling_robot_or_session_cannot_change_this_owners_support():
    fs,ps=fixture()
    ps[0]['source_id']='B_2'
    assert not withheld_native(fs,ps,lambda a,b:True)[1]
