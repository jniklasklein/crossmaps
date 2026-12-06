import sys
import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
import stream_measured_parts as m
from stream_part_collisions import active_veto,arm_metrics,colliders,first_blocked,owner_steps


def frame(key,x=0.,shade=0.):
    T=np.eye(4);T[0,3]=x
    return dict(id=key,T_local_camera=T,_view_thumbnail=np.full((3,3),shade),stamp_ns=1,source_id='A')


class CausalParts(unittest.TestCase):
    def test_distinct_geometry_needs_two_disjoint_pairs(self):
        a,b,c,d=frame('a'),frame('b'),frame('c',.2,.5),frame('d')
        good=(a,b,np.eye(4)),(c,d,np.eye(4))
        self.assertTrue(m.agrees(*good))
        self.assertFalse(m.agrees(good[0],(c,b,np.eye(4))))       # same peer exposure
        self.assertFalse(m.agrees(good[0],(frame('c',0,.5),d,np.eye(4)))) # parked
        self.assertFalse(m.agrees(good[0],(frame('c',.2),d,np.eye(4)))) # odom only
        wrong=np.eye(4);wrong[0,3]=.4
        self.assertFalse(m.agrees(good[0],(c,d,wrong)))
        self.assertNotIn('rgb',m.capture_ref(dict(a,rgb='unused')))

    def test_one_to_one_in_both_directions(self):
        self.assertEqual(m.unique_pairs(np.array([[.94,.93],[.5,.6]]),.8,.05),[])
        self.assertEqual(m.unique_pairs(np.array([[.94,.4],[.93,.6]]),.8,.05),[])
        self.assertEqual(m.unique_pairs(np.array([[.94,.3],[.5,.95]]),.8,.05),[(0,0),(1,1)])

    def test_sparse_published_part_has_exclusive_measured_pixels(self):
        f=frame('a');f.update(rgb=np.ones((16,16,3),np.uint8),depth=np.ones((16,16)))
        f['depth'][0,0]=np.nan
        masks=np.zeros((3,4,4),bool)
        masks[0].flat[[0,1,2]]=1;masks[1].flat[[2,3]]=1;masks[2].flat[[5,6]]=1
        def obs(_f,_T,ms):
            return [SimpleNamespace(sid=i,scale=.3,xyz=np.ones((10,3)),boundary=.5,salience=.9,
                          plane=.1,mask=np.flatnonzero(v)) for i,v in enumerate(ms)]
        with patch.object(m,'predict',return_value=(masks,None)),patch.object(m,'observations',side_effect=obs):
            self.assertEqual([p.mask.tolist() for p in m.sparse_measured(f)],[[1,2],[5,6]])

    def test_competing_owner_abstains_and_bank_expires(self):
        pred=lambda:SimpleNamespace(center=np.zeros(3),scale=.2)
        t=m.Local()
        first=t.step(frame('a'),[pred(),pred()]);self.assertEqual(len(first),2)
        with patch.object(m,'similarity',return_value=.9):
            self.assertFalse(t.step(frame('b'),[pred()]))
        new=t.step(dict(frame('c'),stamp_ns=100_000_000_000),[pred()])
        self.assertEqual(len(new),1);self.assertTrue(set(new).isdisjoint(first))

    def test_unavailable_or_incompatible_descriptors_do_not_retrieve(self):
        f=dict(frame('a'),feature_space_id='one',global_descriptor=np.array([1.,0.]))
        p=lambda k,**kw: (dict(f,id=k,**kw),{})
        earlier=p('b');wrong=(dict(earlier[0],id='c',feature_space_id='other'),{});new=p('d')
        self.assertEqual([r['id'] for r,_ in m.peer_candidates(f,[earlier,wrong,new])],['d','b'])
        self.assertEqual([r['id'] for r,_ in m.peer_candidates(dict(f,global_descriptor=None),[earlier,new])],['d'])

    def test_possible_parent_collision_uses_measured_pixels_not_room_bounds(self):
        f=np.zeros((50,70),bool);f[10:20,10:25]=1
        part=np.flatnonzero(f);sparse=part[::4]
        self.assertEqual(colliders(part,{'parent':sparse,'adjacent':sparse+18},f.shape),{'parent'})
        # Spanning the entire bounding rectangle with two isolated points does not cover it.
        self.assertFalse(colliders(part,{'corners':part[[0,-1]]},f.shape))
        self.assertEqual(first_blocked({'x':[9,3,3],'y':[18,5]},2),9)
        self.assertIsNone(first_blocked({'x':[9,9],'y':[8]},2))

    def test_one_object_has_many_parts_not_many_new_detected_objects(self):
        row=lambda t:dict(targets=[t,t],outcome='correct_furnishing',neighbor_spill=False,conflicting_track=False)
        s=arm_metrics([row('a'),row('a'),row('b'),row('b')],{'a'})
        self.assertEqual(s['distinct_new'],['b']);self.assertEqual(s['excess_furnishing_ids_vs_union'],3)

    def test_stream_emits_only_after_four_captures_and_retracts_on_competition(self):
        frames=[]
        for n,(r,x) in enumerate([('A',0),('B',0),('A',.2),('B',.2),('A',.4),('B',.4),('A',.6),('B',.6)]):
            frames.append(dict(frame(str(n),x,x*2),robot_id=r,source_id=r,global_descriptor=np.ones(2),
                               live_owner='replacement' if r=='B' and n>=5 else 'original'))
        class LocalStub:
            next=0
            def step(self,f,rows):return {f['source_id']+f['live_owner']:SimpleNamespace(center=np.zeros(3),scale=.1)}
        def verify(f,g):return dict(ok=True,T_target_source=np.linalg.inv(g['T_local_camera'])@f['T_local_camera'])
        outputs=[];seen=[]
        def arriving():
            for f in frames:
                seen.append(f['id']);yield f
        def emit(event):
            self.assertEqual(event['at_capture'],len(seen));outputs.append(event)
        with patch.object(m,'Local',LocalStub),patch.object(m,'sparse_measured',return_value=[]),patch.object(m,'verify_rgbd',side_effect=verify),patch.object(m,'transformed',side_effect=lambda p,T:p),patch.object(m,'cross_score',return_value=.97):
            final,log,_,_=m.stream(arriving(),on_decision=emit,collect_evidence=False)
        self.assertFalse(final);self.assertFalse(log)
        self.assertEqual([(e['at_capture'],e['state']) for e in outputs],[(4,'witnessed'),(8,'retracted')])
        self.assertEqual(len(set(sum(outputs[0]['witnesses'],()))),4)

    def test_revoked_native_owner_no_longer_masks_part(self):
        p=('A','B')
        steps=[['a',[]],['b',[['X','canonical']]],['c',[['X',None]]],['d',[]]]
        events=[dict(at_capture=1,at_frame='a',parts=p,state='witnessed')]
        shown,d=active_veto(steps,events,{'A':{'X':[0]}})
        self.assertEqual(shown,{p});self.assertEqual(d['transitions'],{'inactive_to_shown':1,'shown_to_hidden':1,'hidden_to_shown':1})
        shown,d=active_veto(steps,events+[dict(at_capture=4,at_frame='d',parts=p,state='retracted')],{'A':{'X':[0]}})
        self.assertFalse(shown);self.assertEqual(d['transitions']['shown_to_inactive'],1)
        # A future witness collision cannot hide a part in a previous capture.
        _,d=active_veto(steps,events,{'A':{'X':[3]}})
        self.assertEqual(d['transitions'],{'inactive_to_shown':1})

    def test_actual_owner_cutoff_is_digest_and_order_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);g=dict(run_id=p.name,schema=1,kind='terminal_estimator_geometry',manually_edited=False,
                                frames={'a':{},'b':{}},native_owner_history=dict(kind='post_capture_confirmed_owners_v1',
                                steps=[['a',[['x','g']]],['b',[['x',None]]]]))
            data=json.dumps(g).encode();(p/'probe-estimator-cutoff.json').write_bytes(data)
            tr=p/'probe-keyframe-truth.json';tr.write_text('{}')
            self.assertIsNone(owner_steps(p,['a','b'])[0])
            tr.write_text(json.dumps(dict(estimator_cutoff_sha256='bad')))
            self.assertEqual(owner_steps(p,['a','b'])[1],'cutoff_digest_mismatch')
            tr.write_text(json.dumps(dict(estimator_cutoff_sha256=hashlib.sha256(data).hexdigest())))
            self.assertIsNone(owner_steps(p,['b','a'])[0]);self.assertIsNotNone(owner_steps(p,['a','b'])[0])


if __name__=='__main__':unittest.main()
