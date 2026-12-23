"""End-to-end orchestration with real backend, no ROS or model downloads."""
from copy import deepcopy
import json
from pathlib import Path
import queue
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from collab_config import validate_config
from collab_demo import observations
from crossmaps_collaborative import FleetApplication


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.config = validate_config({'backend': {'verifications_per_keyframe': 0}})
        self.app = FleetApplication(self.config, self.directory.name, demo=True)
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.app.close)

    def pair(self, step=0):
        packets = observations(step, self.config['robots'])
        for packet in packets:
            self.assertTrue(self.app.offer(packet))
        for _ in packets:
            self.assertTrue(self.app.process_one())
        return packets

    def test_recovered_camera_is_opt_in_live_only_and_epoch_scoped(self):
        app=self.app
        self.assertFalse(app.snapshot()['local_recovery_view'])
        self.assertIsNone(app.image('rover_a','local_objects'))
        app.config['perception']['local_object_recovery']=True
        self.assertFalse(app.snapshot()['local_recovery_view']) # synthetic frames are not object recovery
        app.demo=False
        app.telemetry['rover_a']['session_id']='scene1'
        mock=Mock();app.fleet=mock
        mock.recovery_image.return_value=(b'local-only',12.)
        app.map_epoch_started=11.
        self.assertEqual(app.image('rover_a','local_objects'),(b'local-only','image/jpeg'))
        mock.recovery_image.assert_called_once_with('rover_a','scene1')
        app.map_epoch_started=13.
        self.assertIsNone(app.image('rover_a','local_objects'))
        app.config['perception']['local_object_recovery']=False
        self.assertIsNone(app.image('rover_a','local_objects'))

    def test_two_sources_own_local_maps_until_supplied_alignment(self):
        self.pair()
        state = self.app.snapshot()
        self.assertEqual(state['mode'], 'synthetic_demo')
        self.assertEqual([r['aligned'] for r in state['robots']], [True, False])
        T = np.eye(4); T[:3, 3] = [1.5, .5, 0]
        self.app.command(dict(action='anchor', robot_id='rover_b', reference_robot_id='rover_a', T_reference_local=T.tolist()))
        self.assertTrue(all(r['aligned'] for r in self.app.snapshot()['robots']))
        self.app.command(dict(action='clear_anchor', robot_id='rover_b'))
        self.assertFalse(self.app.snapshot()['robots'][1]['aligned'])

    def test_preview_advances_before_perception_and_duplicate_does_not_refresh(self):
        packets = self.pair()
        before = self.app.snapshot()['robots'][0]
        packet = observations(1, self.config['robots'])[0]
        self.app.offer(packet)
        after = self.app.snapshot()['robots'][0]
        self.assertGreater(after['last_input_stamp_ns'], before['last_processed_stamp_ns'])
        self.assertEqual(after['last_processed_stamp_ns'], before['last_processed_stamp_ns'])
        jpeg, mime = self.app.image('rover_a', 'rgb')
        self.assertEqual(mime, 'image/jpeg')
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
        self.assertFalse(self.app.offer(packets[0]))
        self.assertEqual(self.app.snapshot()['robots'][0]['last_input_stamp_ns'], after['last_input_stamp_ns'])

    def test_shared_camera_relabels_same_capture_on_accept_unlink_and_peer_restart(self):
        self.pair()
        T=np.eye(4); T[:3,3]=[1.5,.5,0]
        self.app.command(dict(action='anchor',robot_id='rover_b',reference_robot_id='rover_a',T_reference_local=T.tolist()))
        snapshot=self.app.snapshot()
        edge=next(link for link in snapshot['entity_links'] if link['compatible_current'])
        self.assertEqual(snapshot['shared_identity_counts']['confirmed_ids'],0)
        robots=['rover_a','rover_b']
        before={r:self.app._image_response(r,'shared_entity') for r in robots}
        local={r:self.app.image(r,'entities') for r in robots}
        stamps={k:v.stamp_ns for k,v in self.app._source_projections.items()}
        self.app.command(dict(action='accept_entity_link',id=edge['id']))
        accepted={r:self.app._image_response(r,'shared_entity') for r in robots}
        state=self.app.snapshot()
        gid=next(e['id'] for e in state['global_entities'] if len(e['members'])>1)
        self.assertEqual(state['shared_identity_counts'],dict(confirmed_ids=1,source_local_ids=2,participating_rovers=2))
        for r in robots:
            view=next(row for row in state['robots'] if row['robot_id']==r)
            self.assertEqual(accepted[r][3],view['shared_entity_revision'])
            self.assertNotEqual(before[r][0],accepted[r][0])
            self.assertNotEqual(before[r][3],accepted[r][3])
            self.assertEqual(before[r][4:],((),False))
            self.assertEqual(accepted[r][4:],((gid,),False))
            self.assertEqual(self.app._image_response(r,'shared_entity')[4:],accepted[r][4:])
            self.assertEqual(self.app.image(r,'entities'),local[r])
        self.assertEqual(stamps,{k:v.stamp_ns for k,v in self.app._source_projections.items()})
        self.app.command(dict(action='unlink_entities',id=edge['id']))
        self.assertEqual(self.app.snapshot()['shared_identity_counts']['confirmed_ids'],0)
        self.assertEqual(self.app.image('rover_a','shared_entity')[0],before['rover_a'][0])
        self.assertEqual(self.app._image_response('rover_b','shared_entity')[4:],((),False))
        self.app.command(dict(action='accept_entity_link',id=edge['id']))
        replaced=observations(2,self.config['robots'])[1];replaced['session_id']='replacement'
        self.app.offer(replaced)
        self.assertEqual(self.app.snapshot()['shared_identity_counts']['confirmed_ids'],0)
        self.assertIsNone(self.app.image('rover_b','shared_entity'))
        self.assertEqual(self.app.image('rover_a','shared_entity')[0],before['rover_a'][0])

    def test_shared_camera_rechecks_revision_if_unlink_arrives_while_rendering(self):
        import crossmaps_collaborative as coordinator
        self.pair()
        T=np.eye(4);T[:3,3]=[1.5,.5,0]
        self.app.command(dict(action='anchor',robot_id='rover_b',reference_robot_id='rover_a',T_reference_local=T.tolist()))
        link=next(l for l in self.app.snapshot()['entity_links'] if l['compatible_current'])
        before=self.app._image_response('rover_a','shared_entity')
        self.app.command(dict(action='accept_entity_link',id=link['id']))
        render=coordinator.render_shared_projection_with_ids
        def revoke(frame,ids):
            self.app.command(dict(action='unlink_entities',id=link['id']))
            return render(frame,ids)
        with patch.object(coordinator,'render_shared_projection_with_ids',side_effect=revoke):
            after=self.app._image_response('rover_a','shared_entity')
        self.assertEqual((after[0],after[3]),(before[0],before[3]))
        self.assertEqual(after[4:],((),False))

    def test_new_session_cannot_inherit_old_alignment_while_waiting(self):
        self.pair()
        new = observations(1, self.config['robots'])[0]
        new['session_id'] = 'restarted'
        self.app.offer(new)
        state = self.app.snapshot()['robots'][0]
        self.assertEqual(state['mapping_status'], 'new_session_pending')
        self.assertFalse(state['aligned'])
        self.assertEqual(state['alignment_state'], 'unaligned')
        self.assertIsNone(state['T_world_camera'])
        self.assertIsNone(state['T_world_local'])
        self.assertIsNone(state['trajectory'])
        self.assertIsNone(state['map_observation_age_s'])
        self.assertIsNone(state['map_update_age_s'])

    def test_session_replacement_hides_even_a_preview_using_that_rover_as_reference(self):
        self.pair()
        cached = self.app.cached
        cached['alignment_evidence']['provisional'] = [dict(source_robot='rover_b', target_robot='rover_a')]
        cached['alignment_evidence']['provisional_diagnostics'] = cached['alignment_evidence']['provisional']
        cached['alignment_evidence'].update(eligible_loop_count=3,
            latest_corroboration=dict(source_robot='rover_b', target_robot='rover_a'))
        b = next(r for r in cached['robots'] if r['robot_id'] == 'rover_b')
        sub = next(m for m in cached['submaps'] if m['robot_id'] == 'rover_b')
        b['alignment_state'] = sub['alignment_state'] = 'provisional'
        sub['T_preview_world_submap'] = np.eye(4).tolist()
        self.app.offer(dict(observations(1, self.config['robots'])[0], session_id='new-reference'))
        snap = self.app.snapshot()
        self.assertEqual(snap['alignment_evidence']['provisional'], [])
        self.assertEqual(snap['alignment_evidence']['provisional_diagnostics'], [])
        self.assertNotIn('latest_corroboration', snap['alignment_evidence'])
        self.assertNotIn('eligible_loop_count', snap['alignment_evidence'])
        self.assertEqual(snap['alignment_revision'], dict(status='waiting', pairs=[], history=[]))
        self.assertNotIn('provisional', [r['alignment_state'] for r in snap['robots']])
        self.assertNotIn('provisional', [m['alignment_state'] for m in snap['submaps']])
        self.assertIsNone(next(m for m in snap['submaps'] if m['robot_id'] == 'rover_b')['T_preview_world_submap'])
        self.assertEqual(sub['alignment_state'], 'provisional')  # presentation didn't mutate the source

    def test_tf_missing_preview_does_not_advance_evidence_or_mapped_time(self):
        self.pair()
        packet = observations(1, self.config['robots'])[0]
        old = self.app.snapshot()['robots'][0]
        mapped = self.app.telemetry['rover_a']['last_mapped_monotonic']
        self.app.offer(dict(packet, preview_only=True, T_local_camera=None,
                            integration_allowed=False))
        self.assertTrue(self.app.process_one())
        new = self.app.snapshot()['robots'][0]
        self.assertEqual(new['status'], 'waiting_for_tf')
        self.assertTrue(new['trajectory']['tracking_lost'])
        self.assertEqual(new['trajectory']['latest'], old['trajectory']['latest'])
        self.assertEqual(old['frames'], new['frames'])
        self.assertEqual(self.app.telemetry['rover_a']['last_mapped_monotonic'], mapped)
        self.assertEqual(old['map_finished_monotonic'], new['map_finished_monotonic'])
        self.app.offer(dict(packet, seq=packet['seq']+1))
        self.assertTrue(self.app.process_one())
        self.assertEqual(self.app.snapshot()['robots'][0]['frames'], old['frames']+1)
        self.assertFalse(self.app.snapshot()['robots'][0]['trajectory']['tracking_lost'])

    def test_map_completion_age_is_separate_from_input_receipt_age(self):
        packet = observations(0, self.config['robots'])[0]
        packet['received_monotonic'] = time.monotonic()-1.
        self.app.offer(packet)
        self.assertTrue(self.app.process_one())
        row = self.app.snapshot()['robots'][0]
        self.assertGreaterEqual(row['map_observation_age_s'] - row['map_update_age_s'], .99)

    def test_idle_verification_is_bounded_and_never_retimes_a_camera_or_runs_on_replay(self):
        self.pair()
        app = self.app
        app.demo = False
        app.backend.backfill_one = Mock(return_value=True)
        original = deepcopy(app.telemetry)
        app.next_idle_verification = 0.
        self.assertTrue(app._idle_verification())
        self.assertEqual(app.telemetry,original)
        self.assertFalse(app._idle_verification())  # rate limit
        app.next_idle_verification = 0.; app.replay = True
        self.assertFalse(app._idle_verification())
        app.replay = False
        app.telemetry['rover_a']['session_id'] = 'restarted adapter awaiting pose'
        self.assertFalse(app._idle_verification())
        app.backend.backfill_one.assert_called_once_with()

    def test_acquisition_feeds_and_recovery_are_independent_of_worker(self):
        reports = queue.Queue()
        self.app.adapters['rover_a'] = dict(process=Mock(), health=reports, output=queue.Queue())
        self.addCleanup(self.app.adapters.clear)
        now = time.monotonic()
        reports.put(dict(status='waiting_for_tf', last_error='late TF',
                         depth_preview_jpeg=b'depth bytes', depth_preview_monotonic=now-1))
        self.app.poll_inputs()
        self.assertEqual(self.app.image('rover_a', 'depth')[0], b'depth bytes')
        state = self.app.snapshot()['robots'][0]
        self.assertGreaterEqual(state['image_age_s']['depth'], 1.)
        self.assertNotIn('depth_preview_jpeg', state['health'])
        self.app.telemetry['rover_a'].update(status='processing_error', last_error='model unavailable')
        reports.put(dict(status='receiving', last_error=None))
        self.app.poll_inputs()
        recovered = self.app.snapshot()['robots'][0]
        self.assertIsNone(recovered['health']['last_error'])
        self.assertEqual(recovered['last_error'], 'model unavailable')

    def test_repeated_camera_stamp_is_reported_stale_despite_fresh_callbacks(self):
        self.pair()
        self.app.telemetry['rover_a']['health'] = dict(rgb_advanced_monotonic=time.monotonic()-20,
                                                     last_rgb_monotonic=time.monotonic())
        state = self.app.snapshot()['robots'][0]
        self.assertGreater(state['frame_age_s'], 19)
        self.assertEqual(state['status'], 'input_stale')

    def test_sim_pause_keeps_honest_wall_age_without_camera_failure_label(self):
        self.pair()
        self.app.config['input']['use_sim_time'] = True
        self.app.telemetry['rover_a']['health'] = dict(clock_mode='simulation',
            simulation_clock_status='paused_or_stalled', rgb_advanced_monotonic=time.monotonic()-20)
        state = self.app.snapshot()['robots'][0]
        self.assertGreater(state['frame_age_s'], 19)
        self.assertEqual(state['status'], 'simulation_paused_or_stalled')

    def test_sim_reset_rejects_queued_and_new_observations_until_restart(self):
        self.pair()
        self.app.config['input']['use_sim_time'] = True
        packet = observations(1, self.config['robots'])[0]
        self.app.offer(packet)
        before = len(self.app.backend.keyframes)
        self.app.telemetry['rover_a']['health'] = dict(clock_mode='simulation',
            simulation_clock_status='reset_restart_required')
        self.assertFalse(self.app.process_one())
        self.assertFalse(self.app.offer(observations(2, self.config['robots'])[0]))
        self.assertEqual(len(self.app.backend.keyframes), before)
        self.assertEqual(self.app.snapshot()['robots'][0]['status'], 'simulation_reset_restart_required')

    def test_snapshot_is_detached_and_strict_json(self):
        self.pair()
        state = self.app.snapshot()
        json.dumps(state, allow_nan=False)
        state['robots'][0]['status'] = 'tampered'
        state['submaps'].clear()
        fresh = self.app.snapshot()
        self.assertNotEqual(fresh['robots'][0]['status'], 'tampered')
        self.assertEqual(len(fresh['submaps']), 2)

    def test_processing_error_preserves_preview_and_other_source_can_continue(self):
        packet = observations(0, self.config['robots'])[0]
        packet['K'] = np.zeros((3, 3))
        self.app.offer(packet)
        self.assertFalse(self.app.process_one())
        self.assertEqual(self.app.snapshot()['robots'][0]['status'], 'processing_error')
        self.assertIsNotNone(self.app.image('rover_a', 'rgb'))
        self.app.offer(observations(0, self.config['robots'])[1])
        self.assertTrue(self.app.process_one())
        self.assertIsNone(self.app.snapshot()['active_robot'])

    def test_recorded_camera_cursor_is_source_scoped_and_does_not_change_default(self):
        self.pair()
        self.pair(10)
        self.app.close()
        replay = FleetApplication(self.config, self.directory.name, replay=True)
        self.addCleanup(replay.close)
        state = replay.snapshot()
        a, b = state['robots']
        captures = a['recorded_captures']
        self.assertEqual(len(captures), 2)
        self.assertEqual(captures[0]['offset_s'], 0)
        first, last = (f['id'] for f in captures)
        self.assertIsNone(self.app._recorded_image('rover_a','rgb',first))
        self.assertIsNone(replay._recorded_image('rover_a','depth',b['recorded_captures'][0]['id']))
        self.assertIsNone(replay._recorded_image('rover_a','sam',first))
        self.assertIsNone(replay._recorded_image('rover_b','shared_entity',last))
        for view in ('rgb', 'depth', 'shared_entity'):
            default = replay._image_response('rover_a', view)
            earlier, kind = replay._recorded_image('rover_a', view, first)
            self.assertNotEqual(earlier[0], default[0])
            self.assertEqual(earlier[1:3],('image/jpeg',None))
            if view == 'shared_entity':
                self.assertEqual(kind, 'sparse_recorded_support')
                self.assertEqual(earlier[3], a['shared_entity_revision'])
            self.assertEqual(replay._image_response('rover_a', view), default)
            self.assertEqual(replay._recorded_image('rover_a', view, last)[0], default)
        self.assertEqual(replay.snapshot()['revision'], state['revision'])
        replay.telemetry['rover_a']['session_id'] = 'other'
        self.assertIsNone(replay._recorded_image('rover_a', 'rgb', first))

    def test_recorded_replay_no_workers_no_source_writes_and_explicit_ages(self):
        self.pair()
        self.app.close()
        folder = Path(self.directory.name)
        before = {p.name: p.read_bytes() for p in (folder/'evidence').iterdir()}
        replay = FleetApplication(self.config, folder, replay=True)
        self.addCleanup(replay.close)
        self.assertIsNone(replay.worker)
        self.assertIsNone(replay.fleet)
        self.assertEqual(replay.snapshot()['mode'], 'recorded_replay')
        self.assertTrue(all(r['status'] == 'recorded' for r in replay.snapshot()['robots']))
        self.assertIsNone(replay.snapshot()['robots'][0]['image_age_s']['rgb'])
        self.assertIsNotNone(replay.image('rover_a', 'rgb'))
        self.assertIsNotNone(replay.image('rover_a', 'depth'))
        shared=replay._image_response('rover_a','shared_entity')
        self.assertEqual(shared[1:3],('image/jpeg',None))
        self.assertEqual(shared[3],replay.snapshot()['robots'][0]['shared_entity_revision'])
        self.assertIsNone(replay.image('rover_a', 'sam'))
        with self.assertRaises(ValueError):
            replay.command({'action': 'save'})
        with self.assertRaises(ValueError):
            replay.offer(observations(1, self.config['robots'])[0])
        replay.command({'action': 'set_shadow_mode', 'enabled': False})
        replay.close()
        self.assertEqual(before, {p.name: p.read_bytes() for p in (folder/'evidence').iterdir()})


if __name__ == '__main__':
    unittest.main()
