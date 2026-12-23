from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from collections import Counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from whole_route_scorecard import build, route_scope, scoring_route_manifest, view_score, zone
from summarize_whole_route_pair import compare, summarize
from score_preassignment_dense import neighbor_views, neighbor_summary
from maze_world import itinerary


class WholeRouteEvaluation(unittest.TestCase):
    def test_image_neighbor_pairs_once_per_view_across_objects_not_walls_or_diagonals(self):
        gt=np.array([[1,1,1,3],[2,2,1,3],[2,2,2,4],[0,0,0,5]])
        names={1:'reading_nook/book1',2:'reading_nook/book2',3:'reading_nook/lamp',
               4:'architecture/wall/outer',5:'pump_gallery/tank'}
        info={i:{'owner':o} for i,o in [(1,8),(2,8),(3,9),(4,7),(5,0)]}
        clean={i:v['owner'] for i,v in info.items()}
        found=neighbor_views(gt,info,clean,names)
        self.assertEqual(found,{('reading_nook/book1','reading_nook/book2'):'same_dominant_owner',
                                ('reading_nook/book1','reading_nook/lamp'):'clean_separate'})
        summary=neighbor_summary({p:Counter({state:2}) for p,state in found.items()})
        self.assertEqual(summary['global_views']['pair_views'],4)
        self.assertEqual(summary['macro_pair_clean_separation'],.5)
        info[2]={'owner':0}
        self.assertEqual(neighbor_views(gt,info,clean,names)['reading_nook/book1','reading_nook/book2'],'missing_dominant_owner')

    def test_native_all_exposure_mode_rejects_an_omitted_frame_even_with_both_cameras_in_manifest(self):
        manifest=dict(mode='isolated_gazebo_whole_maze',origin_ns=5,robots={
            r:[dict(stamp_ns=t,path=f'{r}/{t}.npz') for t in (5,10)] for r in ('rover_a','rover_b')})
        with tempfile.TemporaryDirectory() as work, patch('sample_maze_bursts.verify_route',
                return_value=([], 'atrium-revisit','1'*64)):
            clip=Path(work)
            for root in (clip,clip/'evaluation'):
                for r in manifest['robots']:
                    (root/r).mkdir(parents=True)
                    for t in (5,10):(root/r/f'{t}.npz').touch()
            receipt=scoring_route_manifest(clip,manifest)
            self.assertEqual(receipt['native_pair_count'],2)
            (clip/'rover_a/11.npz').touch()
            with self.assertRaisesRegex(ValueError,'on-disk exposure inventory'):
                scoring_route_manifest(clip,manifest)

    def test_only_current_measured_member_counts_and_no_future_promotion(self):
        order=list('12345678')
        robots={f:('rover_a','rover_b')[i%2] for i,f in enumerate(order)}
        visible={r:{f:{'crate','pot'} for f in order if robots[f]==r} for r in set(robots.values())}
        # Two observations per source establish independently trustworthy owners at step 4, not before.
        votes={f:{('x','y')[i%2]:'crate'} for i,f in enumerate(order)}
        votes['5']={'not-linked':'crate'}
        votes['7']={'x':'crate','p':'pot'}
        changes={'1':[('x','g')],'2':[('y','g')],'8':[('y',None)]}
        steps=[(f,changes.get(f,[])) for f in order]
        periods={f:'drive_to/room' if int(f)<=4 else 'dwell/room' for f in order}
        score=view_score(order,robots,visible,votes,votes,steps,periods=periods)
        c=score['by_object']['crate']
        self.assertEqual((c['eligible_instance_views'],c['clean_shared'],c['unknown_published_support'],
                          c['local_only']), (7,3,2,2))
        self.assertEqual(score['before_first_peer_sighting_excluded'],{'rover_a':2,'rover_b':0})
        self.assertEqual(score['by_object']['pot']['no_named_measurement'],6)
        self.assertEqual(score['by_route_period']['drive_to/room']['eligible_instance_views'],6)
        self.assertEqual(score['by_route_period']['dwell/room']['eligible_instance_views'],8)

    def test_correct_physical_label_can_switch_canonical_id_between_sightings(self):
        order=list('123456'); robots=dict(zip(order,'ababab'))
        visible={r:{f:{'crate'} for f in order if robots[f]==r} for r in 'ab'}
        votes={f:{robots[f]:'crate'} for f in order}
        steps=[(f,{'1':[('a','g')],'2':[('b','g')],'6':[('a','h'),('b','h')]}.get(f,[])) for f in order]
        score=view_score(order,robots,visible,votes,votes,steps)
        self.assertEqual(score['global_views']['clean_shared'],3)
        self.assertEqual(score['repeated_sightings']['changed_without_common_id'],1)
        self.assertEqual(score['repeated_sightings']['transitions'],3)

    def test_neighbor_contradiction_wins_over_correct_support_no_multiple_votes_per_view(self):
        order=list('123456'); robots={f:'ab'[i%2] for i,f in enumerate(order)}
        visible={r:{f:{'crate'} for f in order if robots[f]==r} for r in 'ab'}
        votes={f:({'x':'crate','z':'crate','p':'pot'} if robots[f]=='a' else {'y':'crate'})
               for f in order}
        steps=[(f,{'1':[('x','g'),('z','h'),('p','h')],'2':[('y','g')]}.get(f,[])) for f in order]
        c=view_score(order,robots,visible,votes,votes,steps)['global_views']
        self.assertEqual(c['eligible_instance_views'],5)
        self.assertEqual((c['conflicting_published_support'],c['clean_shared']), (2,2))

    def test_nonretained_view_cannot_create_a_second_registry_witness(self):
        order=list('1234'); robots=dict(zip(order,'abab'))
        visible={r:{f:{'floor'} for f in order if robots[f]==r} for r in 'ab'}
        measured={f:{robots[f]:'floor'} for f in order}; retained={**measured,'3':{}}
        steps=[(f,{'2':[('a','g'),('b','g')]}.get(f,[])) for f in order]
        c=view_score(order,robots,visible,measured,retained,steps)['global_views']
        self.assertEqual((c['clean_shared'],c['unknown_published_support']), (0,3))

    def test_object_weighting_zones_keep_distinct_walls_and_floors_and_unknowns(self):
        rows={n:dict(final_owners=[1,1],final_state='shared') for n in
              ('architecture/floor/main','architecture/wall/a','reading_nook/book1','reading_nook/book2')}
        for n in ('atrium_rubber_plant/leaves','architecture/wall/b'):
            rows[n]=dict(final_owners=[1,1],final_state='both_local')
        report=build(dict(objects=rows,jointly_visible=6),
                     dict(counts={'both_agree':2,'conflicting':1,'insufficient_labels':3},groups={}),{}, {})
        self.assertEqual(report['global_objects']['shared_recall'],4/6)
        self.assertEqual(report['by_object_zone']['architecture/wall']['shared_recall'],.5)
        self.assertEqual(report['macro_furnished_zones']['mean_shared_recall'],.5)
        self.assertNotIn('east_dispatch_dock',report['macro_furnished_zones']['represented'])
        self.assertEqual(report['by_object_zone']['east_dispatch_dock']['shared_recall'],None)
        self.assertEqual(report['terminal_published_groups']['judged_precision'],2/3)
        self.assertEqual(zone('atrium_rubber_plant/leaves'),'tile_atrium')

    def test_completed_route_with_one_cropped_camera_is_not_primary_evidence(self):
        plan=itinerary('atrium-revisit')
        windows=[dict(id=w['id'],kind=w['kind'],completed=True,start_ns=i*10,end_ns=i*10+5)
                 for i,w in enumerate(plan)]
        stamps={r:[w['start_ns']+1 for w in windows] for r in ('rover_a','rover_b')}
        route=dict(route_windows=windows,route_profile='atrium-revisit',route_status='completed',
                   mode='whole_maze_retained_keyframes',source_gaps={r:{'count':len(ts)} for r,ts in stamps.items()})
        self.assertTrue(route_scope(route,stamps)['primary_eligible'])
        self.assertFalse(route_scope(route,{**stamps,'rover_b':stamps['rover_b'][-2:]})['primary_eligible'])
        self.assertFalse(route_scope({**route,'route_windows':windows[:-1]},stamps)['primary_eligible'])
        self.assertFalse(route_scope({**route,'route_status':'aborted'},stamps)['primary_eligible'])
        self.assertFalse(route_scope({},stamps)['primary_eligible'])
        sample=dict(route,mode='isolated_gazebo_whole_maze_systematic_bursts',source_manifest_sha256='a'*64,
                    evaluation={'sampling_sha256':'b'*64},sampling_stats=dict(bins=5,empty_bins=0,
                    source_pairs=150,selected_pairs=len(windows)))
        result=route_scope(sample,stamps)
        self.assertTrue(result['primary_eligible'])
        self.assertTrue(result['systematic_burst_inventory_verified'])
        self.assertFalse(result['complete_frozen_source_inventory'])
        self.assertFalse(route_scope({**sample,'evaluation':{}},stamps)['primary_eligible'])

    def test_paired_score_refuses_same_count_different_object_or_time_denominator(self):
        bounds=dict(eligible_instance_views=4,clean_shared=1)
        views=dict(by_object={'crate':bounds},by_route_period={'dwell/room':bounds},global_views=bounds)
        report=dict(scope={},visibility_inventory={'jointly_visible':1},object_end_state={'crate':'both_local'},
                    causal_instance_views=views,macro_furnished_zones={'represented':['room']},
                    terminal_published_groups={'wrong':0,'unknown':1})
        candidate=dict(report,object_end_state={'crate':'shared'})
        self.assertEqual(compare(report,candidate)['gained'],['crate'])
        with self.assertRaisesRegex(ValueError,'Different jointly visible'):
            compare(report,dict(report,object_end_state={'pot':'both_local'}))
        with self.assertRaisesRegex(ValueError,'exposure denominator'):
            compare(report,dict(report,causal_instance_views=dict(views,by_route_period={'drive_to/room':bounds})))

    def test_paired_export_annotates_exact_reuse_and_never_counts_its_time_twice(self):
        bounds=dict(eligible_instance_views=4,clean_shared=2,conflicting_published_support=0)
        views=dict(by_object={'reading_nook/lamp':bounds},by_route_period={'dwell/nook':bounds},global_views=bounds)
        fingerprint='a'*64
        states={'reading_nook/lamp':{'final_state':'shared'}}
        strict=dict(objects=states,states={'shared':1},ever_correct_shared=1,losses=0)
        score=dict(scope=dict(primary_eligible=True,sampling_mode='test'),visibility_inventory={},
                   causal_instance_views=views,object_end_state={'reading_nook/lamp':'shared'},
                   global_objects={'bilateral_local':1},terminal_published_groups=dict(agreeing=1,wrong=0,unknown=0),
                   macro_furnished_zones=dict(represented=['reading_nook'],mean_shared_recall=1.))
        shared=dict(whole_route=score,clip_manifest_sha256=fingerprint,config_sha256=fingerprint,captures=2,
                    feature_spaces=[],retention_policy='frozen',mask_channel='native',retained_capture_ids=['a','b'],
                    strict_on_retained=strict,strict_on_all_sensor_observations=strict,retained=2,
                    retained_by_robot={},confirmed_cross_constraints=1,cross_constraint_states={},
                    estimated_cross_geometry={},backend_ingest_ms={'total_s':10},backend_ingest_cpu_seconds=2)
        local=dict(by_class={},by_object_zone={},all_object_views={},all_furnishing_image_neighbors={},
                   lifetime_pure_repeatable_on_both=[],neighbor={},lifetime_pure_pot_pairs={},
                   measured_vs_projected_neighbor_mixing={})
        parity=dict(captures=2,different_backend_inputs=0,different_local_rasters=0)
        files={'stock-shared':shared,'contrast-shared':dict(shared,exact_input_reuse=True),
               'stock-local':local,'contrast-local':dict(local,exact_input_reuse=True),'input-parity':parity,
               'generation':dict(manifest_sha256=fingerprint)}
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)
            for name,data in files.items():(path/(name+'.json')).write_text(json.dumps(data))
            report=summarize(path)
            self.assertEqual(report['arms']['contrast']['shared_score'],'identical_to_stock')
            self.assertIsNone(report['arms']['contrast']['backend_ms'])
            self.assertEqual(report['area_sensitivity']['all_objects']['net'],0)
            (path/'input-parity.json').write_text(json.dumps(dict(parity,different_backend_inputs=1)))
            with self.assertRaisesRegex(ValueError,'reuse'):summarize(path)


if __name__=='__main__':
    unittest.main()
