from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from score_recorded_shared_ids import predict,summarize,object_inventory,terminal_snapshot,grade_camera,camera_judge_grid,camera_cohort,meeting_pair
from score_entities import uid


class RecordingScores(unittest.TestCase):
    def test_phase_pair_depends_only_on_timestamps_not_which_objects_have_links(self):
        w=dict(id='encounter',kind='rendezvous',completed=True,start_ns=10,end_ns=30)
        frames={fid:dict(robot=r,stamp_ns=t) for fid,r,t in [('a0','A',9),('a1','A',12),
            ('a2','A',20),('b1','B',17),('b2','B',28)]}
        self.assertEqual(meeting_pair([w],frames,'encounter'),(3,'a2','b1'))
        self.assertIsNone(meeting_pair([w],{'a2':frames['a2']},'encounter'))
        with self.assertRaises(ValueError):meeting_pair([dict(w,completed=False)],frames,'encounter')

    def test_camera_cohort_includes_unlinked_instances_but_not_sparse_only_captures(self):
        obj={'a':dict(role='furnishing',canonical_ids=['one']), 'b':dict(role='furnishing',canonical_ids=[])}
        def counts(tp,visible,pred):return dict(displayed_correct=tp,truth_visible=visible,displayed_known=pred,
                                               displayed_void=0,wrong_known={})
        exact={'a':counts(3,4,4),'b':counts(0,1,0)}
        sparse={'a':counts(1,4,1),'b':counts(0,1,0)}
        with patch('object_truth.ObjectTruth.from_sdf'),patch('score_recorded_shared_ids.original_camera',
                return_value={'camera_ownership':b'1234'}),patch('score_recorded_shared_ids.grade_camera',
                side_effect=[(exact,sparse,{},'capture_owners_v1'),(sparse,None,{},'sparse_recorded_support')]):
            out=camera_cohort(Path('/tmp/run'),{'frames':{'a':{},'b':{}}},{},{'objects':obj})
        self.assertEqual(out['matched_captures'],1);self.assertEqual(out['total_captures'],2)
        self.assertEqual(out['packet_bytes']['total'],4)
        self.assertEqual(out['groups']['all_jointly_visible']['exact']['truth_coverage'],.6)
        self.assertEqual(out['groups']['furnishing_with_correct_id']['exact']['truth_coverage'],.75)
        self.assertEqual(out['groups']['all_jointly_visible']['sparse']['truth_coverage'],.2)

    def test_dense_and_sparse_judge_the_same_native_pixels_including_nondivisible_edges(self):
        from dataclasses import replace
        from collab_shared_projection import _freeze,projection_step
        from collab_camera_archive import FIELD,encode
        shape=(9,13);rgb=np.zeros((*shape,3),np.uint8)
        f=dict(robot_id='A',session_id='s',stamp_ns=10,rgb=rgb,depth=np.ones(shape,np.float32),
               K=np.eye(3),surfaces=[dict(entity_id='7',points_camera=np.array([[0.,0.,1.]]))])
        # Native image 9 x 13 -> bounded display on [::2,::2], judge on [::8,::8].
        class Judge:
            instances={1:'crate',2:'pot'}
            def label(self,depth,K,T,stride):
                if stride!=8:raise AssertionError(stride)
                truth=np.zeros(shape,int);truth[::8,::8]=[[1,2],[-1,1]]
                return truth[::stride,::stride]
        gid='a'*20;table={uid('entity','A','s','7'):gid};fr={'T_world_camera':np.eye(4)}
        with patch('collab_shared_projection.MAX_PIXELS',30):self.assertEqual(projection_step(shape),3)
        with patch('collab_shared_projection.MAX_PIXELS',40):
            cap=_freeze('A','s',10,0.,rgb[::2,::2],np.full((5,7),7,np.int32))
            f[FIELD],_=encode(f,cap)
            actual,control,grid,mode=grade_camera(f,fr,table,Judge(),{'crate':{gid}})
            self.assertEqual(mode,'capture_owners_v1');self.assertEqual(grid,dict(
                native_height=9,native_width=13,raster_step=2,judge_stride=8,sample_origin_xy=[0,0],
                sample_height=2,sample_width=2,known_samples=3,void_samples=1))
            self.assertEqual(actual['crate'],dict(displayed_correct=2,truth_visible=2,displayed_known=3,
                displayed_void=1,wrong_known={'pot':1},iou_on_known=.6667,truth_coverage=1.,precision_on_known=.6667))
            self.assertEqual((control['crate']['truth_visible'],control['crate']['displayed_correct'],
                              control['crate']['truth_coverage']),(2,1,.5))
            with self.assertRaisesRegex(ValueError,'registered'):
                camera_judge_grid(f,replace(cap,owners=cap.owners[:-1]),Judge(),fr['T_world_camera'])
            del f[FIELD]
            sparse,no_control,_,kind=grade_camera(f,fr,table,Judge(),{'crate':{gid}})
            self.assertEqual(kind,'sparse_recorded_support');self.assertIsNone(no_control);self.assertEqual(sparse,control)
    def test_regeneration_refuses_augmented_run_even_if_selected_tail_has_no_mask(self):
        from score_source_mask_tracks import evaluate
        d=Path('/tmp/mock/simulation/gazebo/.runtime/a-run')
        frames=[dict(surfaces=[dict(local_id='maskseg:3',entity_id='mask:3')]),dict(surfaces=[])]
        for config,inputs in ((b'{}',frames),(b'{"perception":{"source_mask_tracks":true}}',frames[1:])):
            with patch('score_source_mask_tracks.load_inputs',return_value=(None,inputs,{})), \
                 patch.object(Path,'read_bytes',return_value=config), self.assertRaisesRegex(ValueError,'score_recorded_shared_ids'):
                evaluate(d,tail=1)

    def test_three_empty_estimators_reuse_only_the_recorded_surfaces(self):
        class B:
            def _update_entities(self):
                self.calls.append((self.store_dir,dict(self.entity_links),self.config['object_rgbd_certificates'],
                                   [s['local_id'] for s in self.keyframes['f']['surfaces']]))
                self.inferred_memberships={}
        b=B();b.calls=[];b.config={'object_rgbd_certificates':True};b.store_dir='/recording'
        b.entity_links={'historical':1}
        f=dict(id='f',surfaces=[dict(local_id='7',entity_id=None),dict(local_id='maskseg:3',entity_id='mask:3')])
        self.assertEqual(len(predict(b,[f],'run')),3)
        self.assertEqual(b.calls,[(None,{},False,['7']),(None,{},True,['7']),(None,{},True,['7','maskseg:3'])])
        self.assertEqual(b.entity_links,{'historical':1})
        self.assertEqual(len(f['surfaces']),2)

    def test_actual_recovered_names_denominators_and_endpoint_impurity_are_separate(self):
        run='run';floor='architecture/floor/parquet';can='room/can';crate='room/crate'
        rows=[];groups=[];links=[];point={};membership={}
        visible={r:{r+'1':{floor,can,crate}} for r in ('A','B')}
        for i,labels in enumerate(((floor,floor),(can,can),(crate,can),(None,can))):
            bundle=[]
            for r,t in zip(('A','B'),labels):
                sid=str(i);eid=str(i+10);f=r+'1'
                rows.append(dict(robot=r,frame=f,segment=r+sid,session='s',raw_sid=sid,raw_eid=None,
                                 truth=t,kind='object' if t else 'unknown'))
                bundle.append(uid('entity',r,'s',eid))
                membership[(f,sid)]=eid
                votes=Counter({t:10}) if t else Counter()
                if i==1 and r=='B':votes=Counter({can:8,crate:2})
                point[f,sid]=votes,10
            groups.append(dict(id='g'+str(i),members=[{'id':m} for m in bundle]))
            links.append(dict(id=str(i),members=bundle,state='accepted'))
        cohort=dict(run_id=run,visibility=visible,prominent=visible,rows=rows,point_votes=point,
                    frames=2,retained=2,checkpoint_frames=3,modeled_objects=3)
        frozen=dict(schema=1,run_id=run,sample='terminal',global_entities=groups,entity_links=links)
        out=summarize(cohort,frozen,membership,True)
        self.assertEqual(out['architecture'],dict(recovered=1,jointly_visible=1,recovered_names=[floor]))
        self.assertEqual(out['furnishings'],dict(recovered=1,jointly_visible=2,recovered_names=[can]))
        self.assertEqual((out['effective_links'],out['wrong_links'],out['unscored_links'],out['mixed_endpoint_links']),
                         (4,1,1,1))
        self.assertEqual(out['mixed'][0]['link'],'1')
        # An inactive historical link still present in the archive is not a
        # current shared ID, even if stale endpoint groups would seem to match.
        for e in links:e.update(active=True,alignment_valid=True,compatible_current=True)
        links[0]['compatible_current']=False
        report,canonical=object_inventory(cohort,frozen,membership)
        self.assertFalse(report['objects'][floor]['correct_shared_id'])
        self.assertTrue(report['objects'][can]['correct_shared_id'])
        self.assertEqual(report['objects'][crate]['wrong_ids'],['g2'])
        self.assertEqual(report['objects'][can]['mixed_ids'],['g1'])
        self.assertEqual(report['excess_confirmed_ids'],0)
        self.assertEqual(set(canonical.values()),{'g1','g2','g3'})

    def test_terminal_only_refuses_incomplete_or_foreign_snapshots(self):
        snap=dict(schema=1,run_id='one',sample='terminal',entity_links=[],global_entities=[],inferred_memberships=[])
        frozen=dict(schema=1,run_id='one',associated=1,retained=1,frames={'frame':{}},identity_snapshot=snap)
        self.assertEqual(terminal_snapshot(Path('one'),frozen),snap)
        for altered in (dict(frozen,associated=0),dict(frozen,identity_snapshot=dict(snap,sample='live')),
                        dict(frozen,identity_snapshot=dict(snap,run_id='two'))):
            with self.assertRaises(ValueError):terminal_snapshot(Path('one'),altered)

