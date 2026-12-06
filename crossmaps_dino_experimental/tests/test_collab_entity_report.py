from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from collab_entity_report import attach_entity_score


class EntitySidecarTests(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.root=Path(f.name)
        self.path=self.root/'entity-evaluation.json'
        self.report=dict(run_id='t1',status='ready',terminal_sample=True,
                         benchmark=dict(run_id='t1',status='completed',scenario_id='rendezvous_maze_v1'),
                         coverage=dict(associated=4,keyframes=5,missing=1))
        local=dict(visible_object_views=4,detected_object_views=1,entity_object_views=0,
                   entity_view_recall=0.,object_view_recall=.25,
                   entity_identity=dict(pair_precision=None,pair_recall=0.),oversized_object_table=['discard'])
        self.score=dict(schema=1,run_id='t1',frames=4,status='ready',scope='sparse_retained_support',
            identity_source='terminal',local_identity_source='selected_snapshot_inferred_memberships',
            local={r:deepcopy(local) for r in ('rover_a','rover_b')},collaborative=dict(
                shared_visible_objects=2,recovered_shared_visible_objects=0,correct_links=0,wrong_links=0,
                structure_only_links=2,unscored_links=1,extra_detail='discard'))

    def attach(self,score=None,report=None):
        if score is not None: self.path.write_text(json.dumps(score))
        result=deepcopy(report if report is not None else self.report)
        attach_entity_score(result,self.root)
        return result.get('entity_accuracy')

    def test_projection_is_read_only_bounded_and_preserves_undefined_vs_zero(self):
        self.assertIsNone(self.attach())
        out=self.attach(self.score)
        self.assertEqual(out['status'],'ready')
        self.assertIsNone(out['local']['rover_a']['pair_precision'])
        self.assertEqual(out['local']['rover_a']['pair_recall'],0.)
        self.assertNotIn('discard',str(out))
        self.assertEqual(out['collaborative']['structure_only_links'],2)
        self.assertEqual(json.loads(self.path.read_text()),self.score)

    def test_scene_shadow_is_run_bound_and_does_not_replace_live_metrics(self):
        counts=dict(furnishing=dict(recovered=1,visible=2),wall=dict(recovered=0,visible=1),floor=dict(recovered=1,visible=1))
        row=dict(predictions=5,typed_unique=2,typed_recall_by_family=counts,private_data='discard')
        s=dict(scope='terminal_estimated_pose_shadow',policy='dense-plus-structural-replay-v1',schema=1,
               run_id='t1',captures=4,results=dict(confirmed=row,including_provisional=row))
        path=self.root/'scene-entity-shadow.json'
        for run,shown in [('t1',True),('wrong',False)]:
            path.write_text(json.dumps(dict(s,run_id=run)))
            report=deepcopy(self.report);attach_entity_score(report,self.root)
            self.assertEqual('scene_entity_shadow' in report,shown)
            self.assertNotIn('private_data',str(report))
            self.assertNotIn('entity_accuracy',report)

    def test_do_not_promote_other_run_counterfactual_or_post_parking_links(self):
        for patch in [dict(run_id='other'),dict(frames=5),dict(frames=True),
                      dict(identity_source='latest checkpoint links reconstructed; not terminal membership'),
                      dict(local_identity_source='counterfactual_overrides'),dict(scope='other')]:
            with self.subTest(patch=patch):
                self.assertEqual(self.attach(dict(self.score,**patch))['status'],'unavailable')
        report=dict(self.report,benchmark=dict(self.report['benchmark'],run_id='other'))
        self.assertEqual(self.attach(self.score,report)['status'],'unavailable')

    def test_route_end_proposal_metrics_are_optional_and_separate(self):
        self.assertNotIn('current_proposals', self.attach(self.score)['collaborative'])
        p=dict(correct=2,wrong=0,structure_only=1,unscored=1)
        self.score['collaborative']['current_proposals']=p
        self.assertEqual(self.attach(self.score)['collaborative']['current_proposals'],p)
        p['wrong']=-1
        self.assertEqual(self.attach(self.score)['status'],'unavailable')

    def test_actual_physical_families_are_optional_run_bound_not_shadow(self):
        self.assertNotIn('physical_terminal',self.attach(self.score))
        row=dict(correct=0,jointly_visible=2)
        p=dict(kind='actual_frozen_terminal_shared_id_graph',run='t1',captures=4,
               effective_links=3,excess_confirmed_ids=1,wrong_links=0,mixed_endpoint_links=0,unscored_links=1,
               by_role=dict(furnishing=dict(correct=1,jointly_visible=2),wall=row,floor=row))
        for patch in ({'run':'other'},{'kind':'shadow'},{'captures':True},{'wrong_links':4},
                      {'by_role':dict(p['by_role'],wall=dict(correct=3,jointly_visible=2))}):
            out=self.attach(dict(self.score,physical_terminal=dict(p,**patch)))
            self.assertEqual(out['status'],'ready')
            self.assertNotIn('physical_terminal',out)
        out=self.attach(dict(self.score,physical_terminal=p))['physical_terminal']
        self.assertEqual(out['counts'],dict(furnishing=[1,2],wall=[0,2],floor=[0,2]))
        self.assertEqual(out['excess_confirmed_ids'],1)
        cams=dict(captures=4,jointly_visible=dict(furnishing=2,wall=2,floor=2),
                  recovered=dict(furnishing=2,wall=0,floor=0),wrong_bilateral=0,ambiguous_or_insufficient=1)
        for patch,ok in (({},True),({'captures':True},False),({'captures':3},False),({'recovered':{'wall':1}},False),
                         ({'ambiguous_or_insufficient':2},False)):
            r=self.attach(dict(self.score,physical_terminal=dict(p,camera_masks=dict(cams,**patch))))
            self.assertEqual('camera_masks' in r['physical_terminal'],ok)
        summary=dict(scope='causal_parts_not_canonical',native=1,visible=2,additional=1,clean_additional=1,
                     union=2,proposals=3,redundant=1,spill=0,unscored=1)
        for change,ok in (({},True),({'native':0},False),({'union':3},False),({'proposals':0},False),({'scope':'terminal_hindsight'},False)):
            report=self.attach(dict(self.score,physical_terminal=p,measured_part_shadow=dict(summary,**change)))
            self.assertEqual('measured_part_shadow' in report,ok)
        stages=dict(no_bilateral_segment=0,no_bilateral_owner=0,no_repeated_owner=0,repeated_unlinked=1)
        for counts,ok in ((stages,True),(dict(stages,repeated_unlinked=2),False),(dict(stages,no_bilateral_owner=False),False)):
            augmented=self.attach(dict(self.score,physical_terminal=dict(p,furnishing_misses=counts)))
            self.assertEqual('furnishing_misses' in augmented['physical_terminal'],ok)

    def test_shadow_part_comparison_never_replaces_actual_result(self):
        row=dict(correct_links=4,wrong_links=1,correct_pairs=3,predicted_same_pairs=5,true_same_pairs=9)
        self.score['part_shadow']={'baseline':row,'guarded':dict(row,correct_links=2)}
        out=self.attach(self.score)
        self.assertEqual(out['collaborative']['correct_links'],0)
        self.assertEqual(out['part_shadow']['guarded']['correct_links'],2)
        row['correct_pairs']=7
        self.assertNotIn('part_shadow',self.attach(self.score))

    def test_separate_part_link_results_are_optional_and_share_visibility_denominator(self):
        self.assertNotIn('part_link_shadow', self.attach(self.score))
        row=dict(recovered_shared_visible_objects=1,shared_visible_objects=2,wrong_links=0,
                 structure_only_links=0,unscored_links=1,spill_links=1)
        comparison={a:dict(row) for a in ('baseline','symmetric','anchor','additive')}
        self.score['part_link_shadow']=comparison
        result=self.attach(self.score)
        self.assertEqual(result['part_link_shadow'], comparison)
        self.assertEqual(result['collaborative']['recovered_shared_visible_objects'],0)
        comparison['anchor']['shared_visible_objects']=3
        self.assertNotIn('part_link_shadow', self.attach(self.score))

    def test_part_cards_are_bounded_and_distinguish_review_from_merging(self):
        m=dict(robot_id='A',session_id='run',local_segment_id='3',parent_uid='17',image='not-for-polling')
        self.score['part_reviews']=dict(supported_count=1,parent_basis='route_end',items=[
            dict(members=[m,dict(m,robot_id='B')],parents_linked=False)])
        projected=self.attach(self.score)
        self.assertFalse(projected['part_reviews']['items'][0]['parents_linked'])
        self.assertNotIn('not-for-polling',str(projected))
        self.assertEqual(projected['collaborative']['correct_links'],0)

    def test_malformed_and_oversized_file_are_isolated_but_incomplete_trials_are_silent(self):
        bad=dict(self.score,local=dict(self.score['local'],rover_a=[]))
        self.assertEqual(self.attach(bad)['status'],'unavailable')
        self.path.write_text('x'*(512*1024+1))
        self.assertEqual(self.attach()['status'],'unavailable')
        for status in ('running','failed','cancelled'):
            self.assertIsNone(self.attach(self.score,dict(self.report,benchmark=dict(self.report['benchmark'],status=status))))
        self.assertIsNone(self.attach(self.score,dict(self.report,terminal_sample=False)))
        for changes in (dict(entity_sample_error='older capture file exists'),dict(status='invalid'),
                        dict(benchmark=dict(self.report['benchmark'],scenario_id='twin_rooms_v1'))):
            with self.subTest(changes=changes):
                self.assertNotEqual((self.attach(self.score,dict(self.report,**changes)) or {}).get('status'),'ready')
        self.path.unlink()
        self.path.symlink_to(self.root/'unrelated')
        self.assertEqual(self.attach()['status'],'unavailable')
