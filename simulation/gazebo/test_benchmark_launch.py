import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import signal

import benchmark_manifest
import sim_control
import test_launcher
import run


class BenchmarkLaunchTests(unittest.TestCase):
    launch_fixture = test_launcher.LauncherTests.launch_fixture

    def test_entity_scoring_requires_matching_complete_terminal_pose_and_identity_export(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'evidence').mkdir()
            p=root/'evidence/evaluation.json'
            good=dict(run_id='trial',status='ready',terminal_sample=True,
                      benchmark=dict(run_id='trial',status='completed'))
            p.write_text(json.dumps(good))
            self.assertTrue(run.final_score(root,'trial',completed_only=True))
            for changed in [dict(run_id='other'),dict(terminal_sample=False),dict(status='invalid'),
                            dict(entity_sample_error='original sample already exists'),
                            dict(benchmark=dict(run_id='other',status='completed')),
                            *[dict(benchmark=dict(run_id='trial',status=s)) for s in ('failed','cancelled','running')]]:
                with self.subTest(changed=changed):
                    p.write_text(json.dumps(dict(good,**changed)))
                    self.assertFalse(run.final_score(root,'trial',completed_only=True))

    def exercise_entity_worker(self,worker_result,expected_launch=True,status='completed',scene=False,boundary=False,graph=False):
        args,root,processes,mocks=self.launch_fixture()
        args.benchmark,args.course,args.appearance,args.local_pose=True,'maze','distinct','wheel'
        args.retrieval_mode,args.exit_after_route,args.duration='multicue',False,None
        args.scene_entity_replay=scene
        args.boundary_evaluation=boundary
        recording=root/'app/.runtime/collaboration/benchmark-logs/evidence'
        recording.mkdir(parents=True)
        (recording/'evaluation.json').write_text(json.dumps(dict(run_id='logs',status='ready',terminal_sample=True,
                                                       benchmark=dict(run_id='logs',status=status))))
        processes[5].poll.return_value=0  # scripted route finished, dashboard is still alive
        if isinstance(worker_result,Exception):
            mocks[2].side_effect=[*processes[:6],worker_result]
        else:
            processes[6].poll.return_value=worker_result
        def experiment(*_args,**_kwargs):
            (root/'logs/probe-keyframe-truth.json').write_text('{}')
            if graph:
                (root/'logs/probe-estimator-cutoff.json').write_text('{}')
            return root/'config.json'
        ticks=[]
        def tick(_):
            ticks.append(processes[4].poll.call_count)  # health-polled dashboard process
            if len(ticks)>=3:
                signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        with patch.object(run,'APP',root/'app'),patch.object(benchmark_manifest,'experiment',side_effect=experiment), \
                patch.object(run.time,'sleep',side_effect=tick):
            self.assertEqual(run.launch(args,'/test/python',root/'logs',{},{},'/gz','/cmake'),0)
        self.assertEqual(len(ticks),3)
        self.assertEqual(len(set(ticks)),3)  # caller, not scorer exit, ended the dashboard
        cmds=[call.args[0] for call in mocks[2].call_args_list]
        evaluators=[c for c in cmds if any(str(v).endswith('/probes/score_entities.py') for v in c)]
        self.assertEqual(len(evaluators),int(expected_launch))  # no duplicate/retry storm
        graphs=[c for c in cmds if any(str(v).endswith('/probes/score_scene_graph.py') for v in c)]
        self.assertEqual(len(graphs),int(expected_launch and graph))
        if graphs:self.assertEqual(graphs[0][-2:],[str(root/'logs'),'--write-sidecar'])
        dense=[c for c in cmds if any(str(v).endswith('/probes/replay_scene_entities.py') for v in c)]
        self.assertEqual(len(dense),int(expected_launch and scene))
        boundaries=[c for c in cmds if any(str(v).endswith('/probes/evaluate_projective_evidence.py') for v in c)]
        self.assertEqual(len(boundaries),int(expected_launch and boundary))
        if boundaries:self.assertEqual(boundaries[0][-2:],[str(root/'logs'),'--publish-dashboard'])
        if dense:self.assertEqual(dense[0][-3:],[str(root/'logs'),'--output',str(recording/'scene-entity-shadow.json')])
        if evaluators:
            self.assertEqual(evaluators[0][-3:],[str(root/'logs'),'--output',str(recording/'entity-evaluation.json')])

    def test_completed_maze_scores_once_then_dashboard_stays_open(self):
        self.exercise_entity_worker(0)

    def test_graph_evaluation_requires_completed_route_and_cutoff(self):
        self.exercise_entity_worker(0,graph=True)
        self.exercise_entity_worker(0,expected_launch=False,status='cancelled',graph=True)

    def test_boundary_evaluator_only_runs_on_completed_route(self):
        self.exercise_entity_worker(0,boundary=True)
        self.exercise_entity_worker(0,expected_launch=False,status='failed',boundary=True)

    def test_requested_dense_scene_scorer_runs_only_on_completed_route(self):
        self.exercise_entity_worker(0,scene=True)
        self.exercise_entity_worker(0,False,status='cancelled',scene=True)

    def test_optional_scorer_nonzero_exit_does_not_stop_dashboard(self):
        self.exercise_entity_worker(5)

    def test_optional_scorer_spawn_failure_does_not_stop_dashboard(self):
        self.exercise_entity_worker(OSError('fixture spawn failure'))

    def test_cancelled_maze_does_not_start_scorer_even_if_truth_file_exists(self):
        self.exercise_entity_worker(0,False,status='cancelled')

    def test_finder_baseline_treatments_can_be_disabled_independently(self):
        from contextlib import nullcontext
        import shlex
        entry = (Path(run.__file__).parent/'start-benchmark.command').read_text()
        cmd = next(line for line in entry.splitlines() if line.startswith('exec ./start.command '))
        argv = shlex.split(cmd)[2:-1]
        for extra,expected in (([],('parallel-view',True,True)),
                 (['--no-perspective-checks'],('parallel-view',False,True)),
                 (['--maze-route','two-view','--no-witness-search'],('two-view',True,False))):
            with patch('sys.argv',['run.py',*argv,*extra]), patch.object(sim_control,'owner',return_value=nullcontext()), \
                    patch.object(run,'prepare',side_effect=lambda a:(a.maze_route,a.perspective_checks,a.witness_search)):
                self.assertEqual(run.main(), expected)

    def test_default_experiment_uses_wall_paint_and_text_without_changing_ordinary_lab(self):
        from contextlib import nullcontext
        for invocation, expected in (([], 'distinct'), (['--benchmark'], 'text-and-paint'),
                (['--benchmark', '--appearance', 'paint-only'], 'paint-only'),
                (['--benchmark', '--appearance', 'identical'], 'identical')):
            with self.subTest(invocation=invocation), patch('sys.argv', ['run.py', *invocation]), \
                    patch.object(sim_control, 'owner', return_value=nullcontext()), \
                    patch.object(run, 'prepare', side_effect=lambda args:args.appearance):
                self.assertEqual(run.main(), expected)

    def test_entity_view_diversity_is_a_benchmark_only_opt_in(self):
        from contextlib import nullcontext, redirect_stderr
        from io import StringIO
        import shlex
        entry=(Path(run.__file__).parent/'start-benchmark.command').read_text()
        default=shlex.split(next(x for x in entry.splitlines() if x.startswith('exec ./start.command ')))[2:-1]
        for argv,expected in ((default,False), (['--benchmark'],False), (['--benchmark','--entity-view-diversity'],True)):
            with patch('sys.argv',['run.py',*argv]), patch.object(sim_control,'owner',return_value=nullcontext()), \
                    patch.object(run,'prepare',side_effect=lambda a:a.entity_view_diversity):
                self.assertIs(run.main(),expected)
        with patch('sys.argv',['run.py','--entity-view-diversity']),redirect_stderr(StringIO()),self.assertRaises(SystemExit):
            run.main()

    def test_furnishing_identity_ablation_uses_identical_pose_and_retrieval_settings(self):
        from types import SimpleNamespace
        settings = dict(retrieval_mode='multicue', course='maze', local_pose='scan')
        treatment = benchmark_manifest.coordinator_config(SimpleNamespace(**settings), run.CONFIG)
        control = benchmark_manifest.coordinator_config(SimpleNamespace(**settings, furnishing_identity=False), run.CONFIG)
        explicit = benchmark_manifest.coordinator_config(SimpleNamespace(**settings, furnishing_identity=True), run.CONFIG)
        self.assertEqual(treatment, explicit)
        for group, name, on, off in [('backend', 'object_rgbd_certificates', True, False),
                ('perception', 'rgbd_detail_regions', 10, 0), ('perception', 'source_mask_tracks', True, False)]:
            self.assertEqual(treatment[group].pop(name), on)
            self.assertEqual(control[group].pop(name), off)
        self.assertEqual(treatment, control)

    def test_registration_defaults_to_maze_with_single_factor_ablation(self):
        from types import SimpleNamespace
        def profile(course, **kw):
            return benchmark_manifest.coordinator_config(SimpleNamespace(retrieval_mode='multicue',course=course,**kw),run.CONFIG)
        on,off=profile('maze'),profile('maze',rendezvous_registration=False)
        self.assertIs(on['backend'].pop('rendezvous_registration'),True)
        self.assertIs(off['backend'].pop('rendezvous_registration'),False)
        self.assertEqual(on,off)
        self.assertIs(profile('twin-rooms')['backend']['rendezvous_registration'],False)

    def test_maze_local_and_shared_identity_treatments_can_be_ablated_individually(self):
        from types import SimpleNamespace
        def profile(course, **kw):
            return benchmark_manifest.coordinator_config(SimpleNamespace(retrieval_mode='multicue',course=course,**kw),run.CONFIG)
        for group,key in [('backend','structural_floor'),('backend','structural_walls'),('backend','compact_part_links'),('backend','object_residual_guard'),('perception','record_camera_ownership'),
                          ('perception','local_surface_boundaries'),('perception','compact_reacquisition'),('backend','registered_held_view')]:
            on,off=profile('maze'),profile('maze',**{key:False})
            self.assertIs(on[group].pop(key),True)
            self.assertIs(off[group].pop(key),False)
            self.assertEqual(on,off)
            self.assertIs(profile('twin-rooms')[group][key],False)

    def test_owned_control_idle_stop_and_next_run_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIn('No simulation', sim_control.stop(root))
            ack = threading.Event()
            with sim_control.owner(root, interrupt=ack.set):
                with self.assertRaisesRegex(RuntimeError, 'already running'):
                    with sim_control.owner(root):
                        pass
                old = (root/'simulator.lock').read_text()
                result = []
                stopper = threading.Thread(target=lambda: result.append(sim_control.stop(root, 3)))
                stopper.start()
                self.assertTrue(ack.wait(2))
            stopper.join(2)
            self.assertIn('stopped', result[0])
            ack.clear()
            with sim_control.owner(root, interrupt=ack.set):
                self.assertNotEqual(old, (root/'simulator.lock').read_text())
                (root/('stop-'+old)).touch()
                self.assertFalse(ack.wait(.3))

    def test_emitted_arm_preserves_original_config_and_route_hash(self):
        from generate_world import build
        from types import SimpleNamespace
        arms = []
        with tempfile.TemporaryDirectory() as directory:
            for look, mode in [('distinct','multicue'),('identical','geometry')]:
                logs = Path(directory)/look
                sdf = build(logs/'world', scenario='benchmark', appearance=look)
                args = SimpleNamespace(appearance=look,retrieval_mode=mode,noise_seed=2026,
                                       sensor_profile='clean',camera_width=640,render_engine='ogre2')
                diverse = mode == 'geometry'
                if diverse:
                    args.entity_view_diversity = True
                scene = sdf.parent/'scene.json'
                config = benchmark_manifest.experiment(args,scene,run.CONFIG,run.ROOT,logs)
                self.assertEqual(run.validate_simulation_config(config)['backend']['retrieval_mode'], mode)
                self.assertIs(json.loads(config.read_text())['backend']['entity_view_diversity'],diverse)
                self.assertIs(json.loads((logs/'experiment.json').read_text())['entity_view_diversity'],diverse)
                arms.append(json.loads(scene.read_text())['benchmark']['experiment'])
                self.assertIs(arms[-1]['entity_view_diversity'],diverse)
        self.assertEqual(arms[0]['protocol_hash'],arms[1]['protocol_hash'])
        self.assertEqual(arms[0]['code_hash'],arms[1]['code_hash'])
        self.assertNotIn('retrieval_mode',run.validate_simulation_config()['backend'])

    def test_scripted_arm_starts_runner_and_no_navigation_controller(self):
        args, root, processes, mocks = self.launch_fixture()
        args.benchmark, args.appearance, args.exit_after_route = True,'distinct',True
        args.retrieval_mode = 'geometry'
        route = processes[5]
        route.poll.return_value = 0
        recording = root/'app/.runtime/collaboration/benchmark-logs/evidence'
        recording.mkdir(parents=True)
        (recording/'evaluation.json').write_text(json.dumps({'benchmark':{'run_id':'logs','status':'completed'}}))
        with patch.object(benchmark_manifest,'experiment',return_value=root/'config.json'), \
             patch.object(run,'APP',root/'app'):
            self.assertEqual(run.launch(args,'/ros/python',root/'logs',{},{},'/gz','/cmake'),0)
        cmds = [call.args[0] for call in mocks[2].call_args_list]
        self.assertIn('--seed',cmds[0]); self.assertIn('--execute',cmds[-1])
        self.assertIn('--run-dir',cmds[-2]); self.assertFalse(any('navigation.py' in str(c) for c in cmds))

    def test_maze_starts_two_scan_mappers_before_crossmaps_and_the_only_driver(self):
        args, root, processes, mocks = self.launch_fixture()
        args.benchmark, args.course, args.appearance = True,'maze','distinct'
        args.local_pose, args.retrieval_mode, args.exit_after_route = 'scan','multicue',True
        args.maze_route = 'parallel-view'
        processes[7].poll.return_value = 0
        recording = root/'app/.runtime/collaboration/benchmark-logs/evidence'
        recording.mkdir(parents=True)
        (recording/'evaluation.json').write_text(json.dumps({'benchmark':{'run_id':'logs','status':'completed'}}))
        with patch.object(benchmark_manifest,'experiment',return_value=root/'config.json'), \
             patch.object(run,'APP',root/'app'), patch.object(run,'navigation_ready',return_value=True) as ready:
            self.assertEqual(run.launch(args,'/ros/python',root/'logs',{},{},'/gz','/cmake'),0)
        commands=[call.args[0] for call in mocks[2].call_args_list]
        self.assertEqual([(r.args[1],r.args[2]) for r in ready.call_args_list],[('rover_a',80),('rover_b',81)])
        self.assertEqual([i for i,cmd in enumerate(commands) if '--slam-only' in cmd],[3,4])
        self.assertTrue(all('--robot' in commands[i] and '--rviz' not in commands[i] for i in (3,4)))
        self.assertIn('--run-dir',commands[6])
        self.assertEqual([i for i,cmd in enumerate(commands) if '--execute' in cmd],[7])
        from generate_world import build
        self.assertEqual(build.call_args.kwargs['scenario'],'maze')
        self.assertEqual(build.call_args.kwargs['maze_route'],'parallel-view')

    def test_geometry_ablation_never_uses_rgb_cues_for_nomination(self):
        import numpy as np
        from collab_backend import Backend
        frame = dict(geometry_descriptor=np.ones(8),global_descriptor=np.ones(3),
                     _surface_features={'dino':None,'clip':None})
        geom = Backend({'retrieval_mode':'geometry'})
        self.assertEqual(geom._scores(frame,frame), {'geometry':1.})
        self.assertEqual(geom._scores(dict(frame,geometry_descriptor=None),frame), {})
        self.assertEqual(set(Backend()._scores(frame,frame)),{'geometry','appearance'})
        with self.assertRaises(ValueError):
            Backend({'retrieval_mode':'unknown'})
