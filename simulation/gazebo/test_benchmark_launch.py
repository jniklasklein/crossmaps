import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import benchmark_manifest
import sim_control
import test_launcher
import run


class BenchmarkLaunchTests(unittest.TestCase):
    launch_fixture = test_launcher.LauncherTests.launch_fixture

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
                scene = sdf.parent/'scene.json'
                config = benchmark_manifest.experiment(args,scene,run.CONFIG,run.ROOT,logs)
                self.assertEqual(run.validate_simulation_config(config)['backend']['retrieval_mode'], mode)
                arms.append(json.loads(scene.read_text())['benchmark']['experiment'])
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
