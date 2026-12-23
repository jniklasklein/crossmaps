import numpy as np

from collab_object_recovery import ObjectRecovery


def frame(stamp, offset=0, objects=(0,), label=-1):
    """Translation causes the correct optical displacement at z=1 m."""
    xyz=np.eye(4);xyz[0,3]=offset/80
    z=np.full((64,96),3.,np.float32); rgb=np.full((*z.shape,3),120,np.uint8)
    m=[]; owners=np.zeros(z.shape,np.int32)
    for dx in objects:
        x=45+dx-offset
        mask=np.zeros(z.shape,bool);mask[22:35,x:x+12]=True
        z[mask]=1.;rgb[mask]=[70,100,150];owners[mask]=label
        m.append(mask)
    return dict(stamp=int(stamp*1e9),depth=z,K=np.array([[80.,0,48],[0,80,32],[0,0,1.]]),
                pose=xyz,bgr=rgb,owners=owners,masks=m,step=1,calibration='c')


def test_distinct_pose_and_fresh_measurement_required_and_input_is_readonly():
    layer=ObjectRecovery();a=frame(1)
    z,ids=layer.observe(**a);assert np.array_equal(a['owners'],z) and not ids
    b=frame(2);assert not (layer.observe(**b)[0]>0).any()
    c=frame(3,6); before=c['owners'].copy(); z,ids=layer.observe(**c)
    assert ids==('object:local:1',) and (z==1).sum()>=120
    assert np.array_equal(c['owners'],before) and not (z[~c['masks'][0]]>0).any()
    d=frame(4,6);d['masks']=[]
    assert np.array_equal(layer.observe(**d)[0],d['owners'])


def test_neighboring_identical_objects_have_separate_measured_tracks():
    layer=ObjectRecovery();a,b=(frame(t,s,objects=(-13,3)) for t,s in ((1,0),(2,6)))
    layer.observe(**a);out,ids=layer.observe(**b)
    assert len(set(ids))==2
    left,right=[set(out[m][out[m]>0].tolist()) for m in b['masks']]
    assert len(left)==len(right)==1 and left.isdisjoint(right)


def test_cannot_relabel_positive_or_overwrite_a_conflicting_tentative_owner():
    layer=ObjectRecovery();layer.observe(**frame(1))
    b=frame(2,6)
    b['owners'][15:16,15:22]=1
    b['owners'][23:25,43:49]=-2  # tentative conventional label 1
    native=b['owners'].copy();out,_=layer.observe(**b)
    assert np.array_equal(out[native>0],native[native>0])
    assert np.array_equal(out[native==-2],native[native==-2])
    assert (out>1).any() and np.array_equal(b['owners'],native)


def test_free_space_retires_track_but_occlusion_does_not():
    layer=ObjectRecovery();layer.observe(**frame(1));layer.observe(**frame(2,6))
    for t in (3,4):
        occ=frame(t,6,objects=());occ['depth'][:]=.55
        layer.observe(**occ)
    assert len(layer.tracks)==1
    for t in (5,6):
        layer.observe(**frame(t,6,objects=()))
    assert not layer.tracks
    # A returned object needs new independent evidence.
    c=frame(7,6);assert not (layer.observe(**c)[0]>0).any()


def test_calibration_and_mapping_reset_do_not_reuse_prior_evidence():
    s=ObjectRecovery();s.observe(**frame(1))
    b=frame(2,6);b['calibration']='new';assert not (s.observe(**b)[0]>0).any()
    s.reset_continuity()
    assert not (s.observe(**frame(3))[0]>0).any()


def test_slot_index_is_not_assumed_to_be_an_entity_id():
    s=ObjectRecovery()
    for i,x in enumerate((0,6)):
        a=frame(i+1,x,label=2);a['local_ids']=('a','stool')
        s.observe(**a)
    c=frame(3,12);c['local_ids']=('stool','a');out,names=s.observe(**c)
    assert names.index('stool')==0 and set(out[c['masks'][0]])=={1}
    assert 'object:local:1' not in names


def test_missing_identity_band_does_not_separate_a_continuous_surface():
    s=ObjectRecovery()
    for t,offset in ((1,0),(2,6)):
        a=frame(t,offset)
        # A proposed subregion of a single, larger measured body: the ID
        # stops short of the subregion, but the metric surface does not.
        border=45-offset
        a['depth'][25:32,border-9:border]=1.
        a['owners'][25:32,border-9:border-5]=3
        out,_=s.observe(**a)
    assert not np.any(out[a['masks'][0]]>0) and s.diagnostics['contested_new_objects']==1


def test_foreground_occluder_is_not_evidence_for_a_new_background_instance():
    s=ObjectRecovery()
    for t,offset in ((1,0),(2,6)):
        a=frame(t,offset);x=45-offset
        a['depth'][22:35,x-4:x]=.91;a['owners'][22:35,x-4:x]=3
        out,_=s.observe(**a)
    assert not np.any(out[a['masks'][0]]>0) and s.diagnostics['contested_new_objects']==1


def test_native_reuse_never_overrules_a_different_tentative_object():
    s=ObjectRecovery();names=('A','B')
    for t,offset in ((1,0),(2,6)):
        a=frame(t,offset,label=1);a['local_ids']=names;s.observe(**a)
    a=frame(3,12);a['local_ids']=names; a['owners'][24:26,34:38]=-3
    before=a['owners'].copy();out,_=s.observe(**a)
    assert (out[before==-3]==-3).all() and (out==1).any()


def test_reobserving_even_the_exact_same_tentative_id_cannot_promote_its_pixels():
    s=ObjectRecovery();names=('11','other')
    for t,offset in ((1,0),(2,6)):
        a=frame(t,offset,label=1);a['local_ids']=names;s.observe(**a)
    a=frame(3,12);a['local_ids']=names
    a['owners'][24:26,34:38]=-2  # tentative palette entry 1 ("11"), not "2"
    before=a['owners'].copy();out,_=s.observe(**a)
    assert (out[before==-2]==-2).all() and (out==1).any()
    assert not np.any((out!=before)&~((before==0)|(before==-1)))


def test_palette_cannot_contain_the_reserved_output_namespace():
    a=frame(1);a['local_ids']=('object:local:1',)
    s=ObjectRecovery();out,names=s.observe(**a)
    assert names==a['local_ids'] and out is a['owners'] and not s.tracks
