"""Pure camera rendering and runner fences; no ROS, pretrained weights or network."""
import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from collab_clip_query import (FEATURE_DEFAULTS, QueryUnavailable, camera_entities, camera_heatmap,
                              effective_space,request_fields)
from collab_config import validate_config
from collab_perception import FEATURE_KEYS
from collab_shared_projection import SharedProjection
from collab_demo import observations
from crossmaps_collaborative import FleetApplication


def test_historical_signature_bound_to_tag_and_every_feature_setting():
    cfg=validate_config({'perception':{'parameters':{'clip_model_name':'MobileCLIP2-S2','clip_pretrained':'dfndr2b'}}})
    assert set(FEATURE_DEFAULTS)==set(FEATURE_KEYS)
    pair,sig=effective_space(cfg,'rover_a')
    assert pair==('MobileCLIP2-S2','dfndr2b')
    assert sig=='crossmaps_dino_clip_v1_b0c988544a9fab456e10'
    cfg['robots'][0]['parameters']['clip_pretrained']='not_the_same_weights'
    assert effective_space(cfg,'rover_a')[1]!=sig


@pytest.mark.parametrize('extra',[{'text':' '},{'mode':'DROP'},{'robot':'nope'},
                                  {'text':'water\nbottle'},{'text':'x'*161},{'spoof':True}])
def test_query_rejects_invalid_fields(extra):
    with pytest.raises(ValueError):request_fields(dict({'text':'pot','mode':'entities','robot':'rover_a'},**extra),['rover_a','rover_b'])


def test_heatmap_uses_original_rgb_spatial_regions_not_constant_frame_descriptor():
    bgr=np.zeros((40,80,3),np.uint8); bgr[:,40:,2]=255
    def encode(patches):
        assert len(patches)==15 and all(p.shape[0]==p.shape[1] for p in patches)
        return np.array([[0.,1.] if np.mean(p[...,2])>100 else [1.,0.] for p in patches])
    out=camera_heatmap(bgr,np.array([0.,1.]),encode)
    assert out['score_min']==0 and out['score_max']==1
    assert cv2.imdecode(np.frombuffer(base64.b64decode(out['jpeg_base64']),np.uint8),1).shape==bgr.shape


def test_entities_exclude_unassigned_tentative_conflicting_or_unembedded_pixels():
    owners=np.array([[1,1,0,0],[2,-2,0,-1]],np.int32)
    # bit 0=measured mask, bit 1=independent rival. Mask over owner 1 is conflicting.
    masks=np.array([[0,1,0,3],[0,1,1,1]],np.uint8)
    p=SharedProjection('r','s',1,1.,np.zeros((2,4,3),np.uint8),owners,('chair','table'),masks,('mask:cup','mask:rival'))
    frame={'surfaces':[dict(entity_id=k,clip=v) for k,v in [('chair',[1,0]),('table',[0,1]),
                          ('mask:cup',[.6,.8]),('empty',None),(None,[1,0]),('mask:rival',[1,1,1])]]}
    r=camera_entities(frame,p,np.array([1,0]),{'chair':'shared-chair'})
    assert [(i['local_id'],i['pixels'],i['shared_id']) for i in r['entities']]==[
        ('chair',1,'shared-chair'),('mask:cup',2,None),('table',1,None)]
    groups=camera_entities(frame,p,np.array([1,0]),{'chair':'same','table':'same'})['entities']
    consolidated=next(g for g in groups if g['shared_id']=='same')
    assert len(groups)==2 and consolidated['local_ids']==['chair','table'] and consolidated['score']==.5
    with pytest.raises(QueryUnavailable):camera_entities(frame,p,np.ones(5),{})


def test_runner_rejects_demo_mismatched_signature_stale_and_busy(tmp_path):
    cfg=validate_config({'backend':{'verifications_per_keyframe':0}})
    app=FleetApplication(cfg,tmp_path,demo=True)
    req=dict(robot='rover_a',mode='heatmap',text='yellow cup')
    try:
        with pytest.raises(QueryUnavailable,match='Synthetic'):app.text_query(req)
        for pkt in observations(0,cfg['robots']):app.offer(pkt);app.process_one()
        app.demo=False
        with pytest.raises(QueryUnavailable,match='signature'):app.text_query(req)
        f=next(f for f in app.backend.keyframes.values() if f['robot_id']=='rover_a')
        f['feature_space_id']=effective_space(cfg,'rover_a')[1]
        f['received_monotonic']=1
        with pytest.raises(QueryUnavailable,match='30 seconds'):app.text_query(req)
        with app._query_lock,pytest.raises(QueryUnavailable,match='Another'):app.text_query(req)
    finally:app.close()


def test_first_request_is_discarded_if_map_resets_during_query(tmp_path):
    cfg=validate_config({'backend':{'verifications_per_keyframe':0}})
    app=FleetApplication(cfg,tmp_path,demo=True)
    try:
        for pkt in observations(0,cfg['robots']):app.offer(pkt);app.process_one()
        app.demo=False
        f=next(f for f in app.backend.keyframes.values() if f['robot_id']=='rover_a')
        f['feature_space_id']=effective_space(cfg,'rover_a')[1]
        import time
        f['received_monotonic']=time.monotonic()
        def images(_,p):
            app.map_generation='next'
            return np.tile([1.,0.],(len(p),1))
        app._query_encoder=SimpleNamespace(bundle=lambda *_:{},text=lambda *_:np.array([1.,0.]),images=images)
        with pytest.raises(QueryUnavailable,match='changed'):
            app.text_query(dict(robot='rover_a',mode='heatmap',text='yellow cup'))
    finally:app.close()


def test_repeated_prompts_on_a_retained_frame_share_visual_work_not_text_vectors(tmp_path):
    cfg=validate_config({'backend':{'verifications_per_keyframe':0}})
    app=FleetApplication(cfg,tmp_path,demo=True)
    try:
        for pkt in observations(0,cfg['robots']):app.offer(pkt);app.process_one()
        app.demo=False
        f=next(f for f in app.backend.keyframes.values() if f['robot_id']=='rover_a')
        f['feature_space_id']=effective_space(cfg,'rover_a')[1]
        import time
        f['received_monotonic']=time.monotonic()
        counts=[]
        def encode(bundle, patches):
            counts.append(len(patches))
            return np.tile([1.,0.],(len(patches),1))
        app._query_encoder=SimpleNamespace(bundle=lambda *_:{},text=lambda _,s:np.array([1.,0.] if s=='cup' else [0.,1.]),images=encode)
        req=dict(robot='rover_a',mode='heatmap',text='cup')
        a=app.text_query(req); b=app.text_query(dict(req,text='floor'))
        assert counts==[15] and a['score_max']==1 and b['score_max']==0
        assert a['capture_id']==b['capture_id'] and not b['confidence_guided']
    finally:app.close()
