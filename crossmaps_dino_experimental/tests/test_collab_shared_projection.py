import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from collab_shared_projection import (LOCAL_BGR, UNKNOWN_BGR, add_mask_tracks, projection_from_keyframe,
                                      projection_from_node, render_shared_projection,
                                      render_shared_projection_with_ids, shared_bgr)


CANONICAL='803cd89b4a1342e34fb1'


def test_arbitration_only_sets_measured_grid_samples_and_preserves_every_source_pixel():
    from collab_shared_projection import SharedProjection,arbitrated_measured_frame
    owners=np.full((17,23),-13,np.int32);owners[1,2]=31
    frame=SharedProjection('a','sess',1,1.,np.zeros((*owners.shape,3),np.uint8),owners,())
    fixed=owners[::3,::3].copy();pred=fixed.copy();pred[1:3,2:4]=1
    d=np.ones(owners.shape,np.float32);out=arbitrated_measured_frame(frame,fixed,pred,('new',),d,1,3)
    edited=np.zeros(owners.shape,bool);edited[::3,::3]=pred==1
    assert np.array_equal(out.owners==out.local_ids.index('new')+1,edited)
    assert out.owners[1,2]==out.local_ids.index('31')+1
    assert (out.owners[~edited&(owners<0)]==-(out.local_ids.index('12')+2)).all()
    assert (frame.owners[edited]==-13).all() and not out.owners.flags.writeable


def live_frame(robot, eid, *, dominant=False, guessed=False):
    bgr=np.full((80,350,3),85,np.uint8)
    ids=np.zeros((80,350),np.int32);ids[10:70,15:150]=21
    observed=ids>0
    y,x=np.indices(ids.shape);unknown=(y>20)&(y<75)&(x>180)&(x<290)
    ctx=dict(id_image=ids,masks=[observed,unknown],decisions=[dict(mask=0,winner=21)],
             entity_display_decisions=[dict(mask=0,display_owner=eid,display_provisional=guessed)])
    header=SimpleNamespace(stamp=SimpleNamespace(sec=9,nanosec=7))
    n=SimpleNamespace(last_segment_projection_context=(ctx,header),seg_w={21:1},
                      entity_memory=SimpleNamespace(pending={},segment_entity={21:1}),_effective_entity_id=lambda _e:eid,
                      get_parameter=lambda k:SimpleNamespace(value={'segment_overlay_raw_support':False,
                         'segment_overlay_fill_masks':True,'segment_overlay_dominant_owner':dominant}[k]))
    f=projection_from_node(n,robot,'session',9_000_000_007,14.,bgr)
    return f,n,bgr


def render_labels(frame,confirmed):
    with patch('collab_shared_projection.cv2.putText',wraps=cv2.putText) as put:
        encoded=render_shared_projection(frame,confirmed)
    return cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR),[c.args[1] for c in put.call_args_list]


class SharedProjectionTests(unittest.TestCase):
    def test_recovery_overlay_only_lifts_matches_with_same_owner_and_depth(self):
        from collab_shared_projection import recovered_camera_frame,render_recovered_camera
        f,_,_=live_frame('A',1)
        raw=np.full((4,8),-1,np.int32);raw[0,4]=-8;raw[1,5]=77;raw[2,5]=-11
        f=replace(f,owners=raw,bgr=np.zeros((4,8,3),np.uint8),local_ids=())
        z=np.ones(raw.shape,np.float32);z[1,1]=2.
        # Source-free grid palette; E77 and tentative E10 never appeared on its four-pixel sampling grid.
        names=tuple(str(n) for n in range(1,8))+('object:local:1',)
        derived=recovered_camera_frame(f,np.array([[8,8]],np.int32),names,z,1,4)
        own,ids=derived.owners,derived.local_ids
        self.assertEqual(ids[own[0,0]-1],'object:local:1')
        self.assertEqual(own[1,1],-1)
        self.assertEqual(ids[own[1,5]-1],'77')
        self.assertEqual(ids[-own[2,5]-2],'10')
        self.assertEqual(own[1,6],-1)
        self.assertFalse(own.flags.writeable)
        self.assertEqual(f.owners[0,0],-1);self.assertEqual(f.local_ids,())
        self.assertTrue(render_recovered_camera(derived).startswith(b'\xff\xd8'))

    def test_visible_ids_are_this_rasters_confirmed_owners_even_without_room_for_text(self):
        f,_,_=live_frame('a',7)
        f=replace(f,bgr=np.zeros((1,6,3),np.uint8),owners=np.array([[0,-1,-10,7,8,11]],np.int32))
        with patch('collab_shared_projection.cv2.putText') as text:
            jpeg,ids,truncated=render_shared_projection_with_ids(f,{'7':CANONICAL,'8':CANONICAL,
                '9':'a'*20,'10':'b'*20,'11':'bad\nvalue'})
        self.assertFalse(text.called)
        self.assertTrue(jpeg);self.assertEqual((ids,truncated),((CANONICAL,),False))
        self.assertEqual(render_shared_projection_with_ids(f,{})[1:],((),False))

    def test_many_visible_ids_are_bounded_sorted_and_marked_truncated(self):
        f,_,_=live_frame('a',7)
        f=replace(f,bgr=np.zeros((1,65,3),np.uint8),owners=np.arange(1,66,dtype=np.int32).reshape(1,65))
        links={str(i):format(65-i,'020x') for i in range(1,66)}
        _,ids,truncated=render_shared_projection_with_ids(f,links)
        self.assertTrue(truncated);self.assertEqual(ids,tuple(sorted(links.values())[:64]))

    def test_same_shared_id_and_colour_in_different_source_namespaces(self):
        a,_,_=live_frame('a',7);b,_,_=live_frame('b',36)
        ia,ta=render_labels(a,{'7':CANONICAL});ib,tb=render_labels(b,{'36':CANONICAL})
        self.assertEqual(ta,tb)
        self.assertIn('Shared '+CANONICAL,ta)
        self.assertIn('Unassigned',tb)
        self.assertEqual(ia.tobytes(),ib.tobytes())
        _,local=render_labels(b,{'7':CANONICAL})
        self.assertIn('Local E36',local)
        self.assertFalse(any(t.startswith('Shared') for t in local))
        self.assertNotIn(shared_bgr(CANONICAL),(UNKNOWN_BGR,LOCAL_BGR))

    def test_relink_of_immutable_frame_without_new_inference(self):
        f,node,source=live_frame('rover_a',12,dominant=True)
        source[:]=0;node.last_segment_projection_context[0]['id_image'][:]=0
        self.assertEqual(f.bgr[0,0,0],85);self.assertEqual(f.owners[40,40],12)
        self.assertRaises(ValueError, f.owners.setflags,write=True)
        _,shared=render_labels(f,{'12':CANONICAL})
        _,local=render_labels(f,{})
        self.assertIn('Shared '+CANONICAL,shared)
        self.assertIn('Local E12',local)
        self.assertIsNone(projection_from_node(node,'a','session',9_000_000_008,15.,source))

    def test_guessed_local_owner_cannot_be_painted_confirmed(self):
        f,_,_=live_frame('a',42,dominant=True,guessed=True)
        _,labels=render_labels(f,{'42':CANONICAL})
        self.assertIn('Local E42?',labels)
        self.assertFalse(any(t.startswith('Shared') for t in labels))

    def test_only_measured_supplemental_mask_gets_the_confirmed_id(self):
        f,_,_=live_frame('a',58)
        mask=np.zeros(f.owners.shape,bool);mask[24:60,70:125]=True
        overlay=add_mask_tracks(f,[('mask:3',mask)],mask.shape)
        self.assertEqual(render_shared_projection(overlay,{}),render_shared_projection(f,{}))
        ids={'mask:3':CANONICAL}
        self.assertEqual(render_shared_projection_with_ids(overlay,ids)[1],(CANONICAL,))
        _,labels=render_labels(overlay,ids)
        self.assertIn('Local E58',labels); self.assertIn('Shared '+CANONICAL,labels)
        # Two local parts competing for the same pixels cannot claim them.
        overlapped=add_mask_tracks(f,[('mask:3',mask),('mask:7',mask)],mask.shape)
        self.assertEqual(render_shared_projection_with_ids(overlapped,ids)[1],())
        self.assertEqual(overlay.stamp_ns,f.stamp_ns)

    def test_conflicting_measured_tracks_abstain_even_over_confirmed_native_pixels(self):
        f,_,_=live_frame('a',58)
        mask=f.owners==58
        tracks=[('mask:3',mask),('mask:7',mask)]
        native={'58':CANONICAL}
        for order in (tracks,tracks[::-1]):
            overlay=add_mask_tracks(f,order,mask.shape)
            self.assertEqual(render_shared_projection(overlay,native),render_shared_projection(f,native))
            for extra in ({'mask:3':'a'*20,'mask:7':'b'*20},
                          {'mask:3':'a'*20}, {'mask:3':'a'*20,'mask:7':'a'*20}):
                self.assertEqual(render_shared_projection_with_ids(overlay,{**native,**extra})[1],())
            # An unlink is reversible without a new frame; where all measured
            # owners share a canonical ID, the object is not ambiguous.
            same={**native,'mask:3':CANONICAL,'mask:7':CANONICAL}
            self.assertEqual(render_shared_projection_with_ids(overlay,same)[1],(CANONICAL,))
            self.assertEqual(render_shared_projection_with_ids(overlay,native)[1],(CANONICAL,))

    def test_replay_keeps_mask_conflicts_separate_and_depth_tested(self):
        f=dict(robot_id='r',session_id='s',stamp_ns=100,rgb=np.zeros((40,60,3),np.uint8),
               depth=np.ones((40,60),np.float32),K=np.eye(3))
        def surface(e,z):return dict(entity_id=e,points_camera=np.array([[20*z,20*z,z]]))
        f['surfaces']=[surface('58',1.),surface('mask:3',1.),surface('mask:7',1.),
                       surface('mask:9',2.)]
        p=projection_from_keyframe(f,93.)
        self.assertEqual(p.local_ids,('58',))
        self.assertFalse(p.mask_owners.flags.writeable)
        native={'58':CANONICAL}
        self.assertEqual(render_shared_projection_with_ids(p,native)[1],(CANONICAL,))
        self.assertEqual(render_shared_projection_with_ids(p,{**native,'mask:3':'a'*20,'mask:7':'b'*20})[1],())
        self.assertEqual(render_shared_projection_with_ids(p,{**native,'mask:3':CANONICAL,
            'mask:7':CANONICAL,'mask:9':'a'*20})[1],(CANONICAL,))
        # Recorded fragments need no underlying native entity to participate.
        f['surfaces']=f['surfaces'][1:]
        p=projection_from_keyframe(f,93.)
        self.assertEqual(render_shared_projection_with_ids(p,{'mask:3':'a'*20,'mask:7':'b'*20})[1],())
        self.assertEqual(render_shared_projection_with_ids(p,{'mask:3':'a'*20,'mask:7':'a'*20})[1],('a'*20,))

    def test_replay_preserves_strings_and_rejects_occlusions_and_collisions(self):
        f=dict(robot_id='r',session_id='s',stamp_ns=100,rgb_stamp_ns=90,
               rgb=np.zeros((60,300,3),np.uint8),depth=np.ones((60,300),np.float32),K=np.eye(3))
        def surface(e,xyz):return dict(entity_id=e,points_camera=np.array(xyz,dtype=float))
        f['surfaces']=[surface('sofa',[[30,30,1],[25,25,1],[80,80,2]]),
                       surface('desk',[[30,30,1],[230,40,1]])]
        p=projection_from_keyframe(f,93.)
        self.assertEqual(p.stamp_ns,90)
        self.assertEqual(p.local_ids,('sofa','desk'))
        self.assertEqual((p.owners[30,30],p.owners[40,40],p.owners[25,25],p.owners[40,230]),(-1,0,1,2))
        # Same capture, originally measured sparse crosses rather than a grown mask.
        self.assertLess(np.count_nonzero(p.owners),20)
        _,labels=render_labels(p,{'sofa':CANONICAL})
        self.assertIn('Shared '+CANONICAL,labels)
        self.assertIn('Local desk',labels)
        f['surfaces']=[]
        self.assertIsNone(projection_from_keyframe(f,93.))
