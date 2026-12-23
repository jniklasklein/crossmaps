"""Arms share a driving protocol, not a pose source or automatic-merge state."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark_manifest import coordinator_config, experiment
from run import CONFIG, ROOT


class TreatmentTests(unittest.TestCase):
    def test_experimental_arbitration_only_enables_local_layers(self):
        args=SimpleNamespace(course='maze',retrieval_mode='multicue')
        stock=coordinator_config(args,CONFIG)
        args.arbitrate_local_parts=True;treatment=coordinator_config(args,CONFIG)
        self.assertTrue(treatment['input']['use_sim_time'])
        for key in ('local_object_recovery','arbitrate_local_parts'):
            self.assertIs(treatment['perception'].pop(key),True)
            self.assertFalse(stock['perception'].pop(key,False))
        self.assertEqual(treatment,stock)

    def test_local_recovery_only_enables_one_source_layer(self):
        args=SimpleNamespace(course='maze',retrieval_mode='multicue',measured_part_recall=True)
        stock=coordinator_config(args,CONFIG)
        args.local_object_recovery=True
        treatment=coordinator_config(args,CONFIG)
        self.assertIs(treatment['perception'].pop('local_object_recovery'),True)
        self.assertFalse(stock['perception'].pop('local_object_recovery',False))
        self.assertEqual(treatment,stock)

    def test_identity_and_compute_can_be_isolated_without_changing_map_budget(self):
        def cfg(**kw):
            return coordinator_config(SimpleNamespace(course='maze',retrieval_mode='multicue',**kw),CONFIG)
        stock=cfg(); treatment=cfg(contrast_witnesses=True,compute_path='crops')
        self.assertFalse(stock['perception'].get('contrast_witnesses',False))
        self.assertTrue(treatment['perception']['contrast_witnesses'])
        self.assertEqual(stock['backend'],treatment['backend'])
        recall=cfg(measured_part_recall=True)
        self.assertTrue(recall['perception']['contrast_witnesses'])
        self.assertTrue(recall['perception']['measured_part_recall'])
        self.assertFalse(stock['perception'].get('measured_part_recall',False))
        self.assertEqual(stock['backend'],recall['backend'])
        p=cfg(compute_path='crops')['perception']['parameters']
        self.assertTrue(p['clip_exact_crop_acceleration'])
        with self.assertRaises(ValueError):cfg(compute_path='silent-model-skip')

    def test_encounter_repair_is_one_isolated_opt_in(self):
        base=SimpleNamespace(course='maze',retrieval_mode='multicue')
        stock=coordinator_config(base,CONFIG)
        base.encounter_local_constraints=True
        treated=coordinator_config(base,CONFIG)
        self.assertFalse(stock['backend'].get('encounter_local_constraints',False))
        self.assertIs(treated['backend'].pop('encounter_local_constraints'),True)
        stock['backend'].pop('encounter_local_constraints',None)
        self.assertEqual(treated,stock)
        base.encounter_strict_retry=True
        self.assertTrue(coordinator_config(base,CONFIG)['backend']['encounter_strict_retry'])
        base.encounter_local_constraints=False
        with self.assertRaisesRegex(ValueError,'requires'):
            coordinator_config(base,CONFIG)

    def test_parallel_control_stamps_protocol_but_does_not_change_estimator_inputs(self):
        from generate_world import build
        configs, manifests = [], []
        with TemporaryDirectory() as t:
            for route in ('two-view','parallel-view'):
                logs=Path(t)/route; logs.mkdir()
                args=SimpleNamespace(appearance='distinct',retrieval_mode='multicue',course='maze',maze_route=route,
                                     local_pose='scan',noise_seed=2026,sensor_profile='clean',camera_width=960,render_engine='ogre2')
                world=build(logs/'world',scenario='maze',maze_route=route,camera_width=args.camera_width)
                configs.append(json.loads(experiment(args,world.with_name('scene.json'),CONFIG,ROOT,logs).read_text()))
                manifest=json.loads((logs/'experiment.json').read_text())
                self.assertEqual((manifest['route_variant'],manifest['camera_width']),(route,960))
                manifests.append(manifest)
        self.assertEqual(configs[0],configs[1])
        self.assertEqual(configs[1],coordinator_config(args,CONFIG))
        self.assertNotIn('routes',configs[1]); self.assertNotIn('landmarks',configs[1])
        self.assertEqual(manifests[0]['scene_geometry_hash'],manifests[1]['scene_geometry_hash'])
        self.assertNotEqual(manifests[0]['protocol_hash'],manifests[1]['protocol_hash'])

    def test_both_source_local_grids_include_all_three_rendezvous_landmarks(self):
        from maze_world import LANDMARKS, SPAWNS, itinerary
        args=SimpleNamespace(retrieval_mode='multicue',course='maze')
        half=coordinator_config(args,CONFIG)['perception']['parameters']['grid_size_m']/2
        for phase in itinerary():
            if phase['kind'] != 'rendezvous':
                continue
            target=LANDMARKS[phase['id']][1][:2]
            for robot,spawn in SPAWNS.items():
                # Conservative for any initial yaw: inspect distance in a
                # source-centered frame, not just where points fall in Gazebo.
                positions=[p[:2] for p in phase['routes'][robot]] + [target]
                self.assertLess(max(math.dist(spawn[:2],p) for p in positions)+2.,half,
                                (robot,phase['id']))

    def test_map_input_is_selected_on_both_robots_and_true_arm_is_stamped(self):
        protocol, sources = set(), set()
        with TemporaryDirectory() as t:
            for pose, shadow in [('wheel',True),('scan',True),('scan',False)]:
                logs = Path(t)/(pose+str(shadow)); logs.mkdir()
                args = SimpleNamespace(appearance='distinct',retrieval_mode='multicue',local_pose=pose,local_only=shadow,
                                       noise_seed=2026,sensor_profile='clean',camera_width=960,render_engine='ogre2')
                scene = logs/'scene.json'; scene.write_text(json.dumps(dict(robots={},camera_hz=3,
                    benchmark=dict(id='rendezvous_maze_v1',appearance='distinct',phases=[],routes={}))))
                (logs/'crossmaps_lab.sdf').write_text('<sdf><world name="crossmaps_lab"/></sdf>')
                conf = json.loads(experiment(args,scene,CONFIG,ROOT,logs).read_text())
                self.assertEqual([r['local_frame'] for r in conf['robots']],['map' if pose=='scan' else 'odom']*2)
                self.assertEqual(conf['perception']['parameters']['grid_size_m'], 48.)
                self.assertEqual(conf['backend']['max_submaps'],128)
                self.assertEqual(conf['backend']['shadow_mode'],shadow)
                if shadow: self.assertFalse(conf['backend']['provisional_enabled'])
                settings=json.loads(scene.read_text())['benchmark']['experiment']
                self.assertEqual((settings['grid_size_m'],settings['max_submaps']), (48.,128))
                self.assertEqual(settings['local_pose'],pose)
                self.assertEqual(settings['alignment_mode'],'shadow' if shadow else 'automatic')
                protocol.add(settings['protocol_hash']); sources.add(settings['code_hash'])
            self.assertEqual((len(protocol),len(sources)),(1,1))

    def test_maze_preflight_does_not_increase_disk_or_keyframe_limits_or_change_twins(self):
        args=SimpleNamespace(retrieval_mode='multicue',course='maze')
        config=coordinator_config(args,CONFIG)
        self.assertEqual(config['perception']['parameters']['grid_size_m'],48.)
        self.assertEqual(config['backend']['max_submaps'],128)
        twins=coordinator_config(args,CONFIG,scenario_id='twin_rooms_v1')
        base=json.loads(CONFIG.read_text())
        self.assertEqual(twins['perception'],base['perception'])
        self.assertEqual(twins['backend'].get('max_submaps'),base['backend'].get('max_submaps'))
        self.assertEqual(config.get('storage'),base.get('storage'))
        for key in ('max_store_bytes','max_keyframes','submap_points','keyframe_points'):
            self.assertEqual(config['backend'].get(key),base['backend'].get(key))

    def test_different_voxel_extent_or_packet_capacity_is_not_a_paired_trial(self):
        hashes=set()
        with TemporaryDirectory() as t:
            args=SimpleNamespace(appearance='distinct',retrieval_mode='multicue',course='maze',
                                 noise_seed=2026,sensor_profile='clean',camera_width=960,render_engine='ogre2')
            logs=Path(t)
            (logs/'crossmaps_lab.sdf').write_text('<sdf><world name="crossmaps_lab"/></sdf>')
            for side,limit in [(48.,128),(20.,128),(48.,64)]:
                scene=logs/'scene.json'; scene.write_text(json.dumps(dict(robots={},camera_hz=3,
                    benchmark=dict(id='rendezvous_maze_v1',phases=[],routes={}))))
                with patch('benchmark_manifest.MAZE_GRID_SIZE_M',side), patch('benchmark_manifest.MAZE_MAX_SUBMAPS',limit):
                    experiment(args,scene,CONFIG,ROOT,logs)
                hashes.add(json.loads((logs/'experiment.json').read_text())['protocol_hash'])
        self.assertEqual(len(hashes),3)
