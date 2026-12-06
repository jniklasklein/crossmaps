import sys
import unittest
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
from collections import Counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from score_entities import (BACKGROUND, association, classify, collaborative, furnishing_miss_stages, load_cohort, measured_part_summary, missed_id_audit,
                            member_groups, summarize_local, surface_votes)


def row(camera, frame, sid, eid, truth):
    return dict(robot=camera,frame=frame,segment=sid,entity=eid,truth=truth,
                kind='object' if truth not in (None,BACKGROUND) else 'unknown' if truth is None else 'structure')


class EntityScores(unittest.TestCase):
    def test_part_summary_accepts_only_an_exact_clipped_native_timeline(self):
        import hashlib
        native=dict(run_id='same',frames=2,physical_terminal=dict(by_role=dict(furnishing=dict(correct=2,jointly_visible=4))))
        candidate=dict(available=True,distinct_new=['x'],clean_new=['x'],union=3,retained=3,
                       excess_furnishing_ids_vs_union=1,neighbor_spill_links=0,outcomes={'unscored':1})
        ids=hashlib.sha256(b'a\nb').hexdigest(); digest='a'*64
        src=dict(run='same',captures=2,frame_ids_sha256=ids,estimator_cutoff_sha256=digest,native_control='actual',
                 native_distinct=2,results=dict(causal_native_active=candidate))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'probe-keyframe-truth.json').write_text(json.dumps(dict(frames={'b':{},'a':{}},estimator_cutoff_sha256=digest)))
            result=measured_part_summary(folder,src,native)
            self.assertEqual(result['additional'],1);self.assertEqual(result['unscored'],1)
            self.assertIsNone(measured_part_summary(folder,dict(src,results=dict(causal_native_active={'available':False})),native))
            for patch in ({'estimator_cutoff_sha256':'x'},{'frame_ids_sha256':'x'},{'native_distinct':1},{'native_control':'shadow'}):
                with self.assertRaises(ValueError):measured_part_summary(folder,dict(src,**patch),native)

    def test_missed_furnishings_are_partitioned_by_observed_support(self):
        def obj(a,b,role='furnishing',correct=False):
            def rec(v):
                return dict(zip(('classified_segment_captures','locally_owned_captures','best_single_id_captures'),v))
            return dict(role=role,correct_shared_id=correct,source_support=dict(rover_a=rec(a),rover_b=rec(b)))
        ok=(3,3,2)
        objects={i:obj(ok,b) for i,b in enumerate(((0,0,0),(1,0,0),(2,2,1),ok))}
        objects[4]=obj(ok,(0,0,0),'wall');objects[5]=obj(ok,ok,correct=True)
        self.assertEqual(furnishing_miss_stages(objects),dict(no_bilateral_segment=1,no_bilateral_owner=1,
                                                            no_repeated_owner=1,repeated_unlinked=1))

    def test_missed_ids_count_captures_and_score_each_prominent_view_once(self):
        r=[row('a',1,'stable',None,'cup'),row('a',1,'stable',None,'cup'),
           row('a',2,'stable',None,'cup'),row('a',3,'stable',None,'cup'),
           row('a',1,'late',None,'cup'),row('a',4,'late','id','cup'),
           row('a',2,'brief',None,'chair'),row('a',3,'brief',None,BACKGROUND)]
        p={1:{'cup','chair'},2:{'cup','chair'},3:{'cup'},4:{'cup'}}
        got=missed_id_audit(r,p)
        self.assertEqual(got['never_id_segment_target_tracks'],2)
        self.assertEqual(got['never_id_same_target_capture_counts'],dict(one=1,two=0,three_plus=1))
        self.assertEqual(got['coherent_never_id_three_plus_tracks'],1)
        self.assertEqual(got['prominent_breakdown']['coherent_never_id_3plus'],2)
        self.assertEqual(got['prominent_breakdown']['segment_has_id_on_target_elsewhere'],1)
        self.assertEqual(got['prominent_breakdown']['no_classified_segment'],1)
        self.assertEqual(got['prominent_object_views'],6)

    def test_no_clipping_or_depth_borrow_at_edges(self):
        d=np.ones((5,5)); K=np.eye(3)
        labels=np.array([[0,0,0],[0,1,1],[0,1,1]])
        ps=[[2,2,1], [3,2,1], [1,2,1], [-2,2,1], [4,4,2], [2,2,np.nan], [0,0,1]]
        self.assertEqual(surface_votes(ps,d,K,labels,{1:'lamp'},2),{'lamp':2,BACKGROUND:1})

    def test_changed_segmentation_uses_its_new_points_on_the_original_capture(self):
        from types import SimpleNamespace
        from object_truth import ObjectTruth
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'20261128-123400-12345';run.mkdir()
            fid='a'*20; source='sim-a'; robot='rover_a'
            store=root/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence';store.mkdir(parents=True)
            (run/'probe-keyframe-truth.json').write_text(json.dumps(dict(schema=1,run_id=run.name,associated=1,retained=1,
                frames={fid:dict(robot=robot,stamp_ns=1,T_world_camera=np.eye(4).tolist())})))
            (store/'evaluation.json').write_text(json.dumps(dict(run_id=run.name,benchmark=dict(run_id=run.name))))
            (store/'state.json').write_text(json.dumps(dict(schema='crossmaps_collaborative_store_v1',entity_links={},
                robots={robot:source,'rover_b':'sim-b'},sessions={source:dict(keyframe_ids=[fid]),'sim-b':dict(keyframe_ids=[])})))
            s=dict(local_id='s',entity_id='e')
            meta=dict(id=fid,source_id=source,robot_id=robot,session_id='a',stamp_ns=1,surfaces=[s])
            np.savez(store/f'frame-{fid}.npz',metadata=json.dumps(meta),depth=np.ones((16,16)),K=np.eye(3),
                     s0_points_camera=np.tile([4.,4.,1.],(8,1)))
            labels=np.ones((4,4),int);labels[:,2:]=2
            scene=SimpleNamespace(label=lambda *a,**kw:labels,instances={1:'crate',2:'pot'})
            with patch('score_entities.APP',root), patch.object(ObjectTruth,'from_sdf',return_value=scene):
                self.assertEqual(load_cohort(run)['rows'][0]['truth'],'crate')
                changed=dict(s,points_camera=np.tile([8.,4.,1.],(8,1)))
                self.assertEqual(load_cohort(run,predicted_surfaces={fid:[changed]})['rows'][0]['truth'],'pot')
                with self.assertRaisesRegex(ValueError,'precisely'):
                    load_cohort(run,predicted_surfaces={})
                with self.assertRaisesRegex(ValueError,'duplicate'):
                    load_cohort(run,predicted_surfaces={fid:[changed,changed]})

    def test_majority_rejects_unknown_and_mixed(self):
        self.assertEqual(classify(Counter(lamp=5),5),(None,'unknown'))
        self.assertEqual(classify(Counter(lamp=6),20),(None,'unknown'))
        self.assertEqual(classify(Counter(lamp=6,cup=6),12),(None,'mixed'))
        self.assertEqual(classify(Counter(lamp=8,cup=2),10),('lamp','object'))

    def test_missing_id_reduces_recall_same_capture_never_a_pair(self):
        rows=[row('a',1,1,'x','lamp'),row('a',1,2,'x','lamp'),row('a',2,3,None,'lamp'),
              row('a',2,1,'x','basket')]
        a=association(rows,'entity')
        self.assertEqual((a['true_same_pairs'],a['predicted_same_pairs'],a['correct_pairs']),(2,2,0))
        self.assertEqual(a['ids_spanning_multiple_objects'],1)
        self.assertEqual(a['ids_per_object'],{'basket':1,'lamp':1})

    def test_detection_denominator_keeps_completely_missed_objects(self):
        r=[row('a',1,'s','e','lamp'),row('a',1,'another',None,'lamp'),row('a',1,'bad','x',None)]
        local=summarize_local(r,{1:{'lamp','basket'},2:{'lamp'}},2)
        self.assertEqual(local['object_view_recall'],1/3)
        self.assertEqual(local['detected_objects'],1)
        self.assertEqual(local['unknown_observations'],1)
        self.assertEqual(local['segment_identity']['fragmented_objects'],1)
        self.assertIsNone(local['entity_identity']['pair_precision'])

    def test_cross_association_compares_only_different_sources(self):
        r=[row('a',1,1,'e1','cup'),row('a',2,1,'e1','cup'),row('b',3,1,'e2','cup')]
        links=[{'id':'link','members':['e1','e2']}]
        groups=member_groups(links,[dict(id='g',members=[dict(id='e1'),dict(id='e2')])],r)
        score=collaborative(r,{'a':{1:{'cup','chair'}},'b':{3:{'cup','chair'}}},links,groups)
        self.assertEqual(score['cross_rover_association']['correct_pairs'],2)
        self.assertEqual(score['cross_rover_association']['pair_precision'],1)
        self.assertEqual(score['shared_object_recall'],.5)

    def test_pending_proposal_scored_once_without_counting_recovery_or_prior_match(self):
        r=[row('a',1,1,'a','cup'), row('b',2,2,'b','cup'),row('b',3,3,'c','lamp')]
        links=[dict(id='p',members=['a','b'],state='proposed',alignment_valid=True,compatible_current=True),
               dict(id='s',members=['a','c'],state='proposed',alignment_valid=True,compatible_current=False)]
        score=collaborative(r,{'a':{1:{'cup'}},'b':{2:{'cup'}}},links,{})
        self.assertEqual(score['current_proposals'],dict(correct=1,wrong=0,structure_only=0,unscored=0))
        self.assertEqual(score['recovered_shared_visible_objects'],0)
        score=collaborative(r,{'a':{},'b':{}},links,{'a':'g','b':'g'})
        self.assertEqual(sum(score['current_proposals'].values()),0)
        self.assertEqual(score['correct_links'],1)

    def test_inactive_edges_not_grouped_structural_link_is_not_correct_object(self):
        r=[row('a',1,1,'a',BACKGROUND),row('b',2,2,'b',BACKGROUND)]
        links=[dict(id='x',members=['a','b'],active=True,alignment_valid=True,compatible_current=False)]
        self.assertFalse(member_groups(links,None,r))
        links[0]['compatible_current']=True
        g=member_groups(links,None,r); score=collaborative(r,{'a':{},'b':{}},links,g)
        self.assertEqual(score['structure_only_links'],1)
        self.assertIsNone(score['target_link_precision'])
        self.assertIsNone(score['shared_object_recall'])


if __name__=='__main__':
    unittest.main()
