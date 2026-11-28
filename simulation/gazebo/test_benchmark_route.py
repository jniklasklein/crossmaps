import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

from benchmark_route import (ROBOTS, STOP, MAX_V, MAX_W, POS_TOL, YAW_TOL, Route, poses_now,
                             ready, save, validate_plan, wrap)
from benchmark_world import CENTERS, itinerary


def simple_plan():
    return {'id':'test', 'phases':[dict(id='negative', kind='alias_negative', dwell_s=2,
                                        routes={r:[[i,0,0]] for i, r in enumerate(ROBOTS)})]}


class RouteTests(unittest.TestCase):
    def test_manifest_bounds(self):
        for mutation in (lambda p:p.update(id=None), lambda p:p.update(phases=[]),
                         lambda p:p['phases'].extend(p['phases']),
                         lambda p:p['phases'][0].update(dwell_s=float('nan')),
                         lambda p:p['phases'][0]['routes'].update(rover_b=[[0,20,180]]),
                         lambda p:p['phases'][0]['routes'].pop('rover_a')):
            plan = simple_plan()
            mutation(plan)
            with self.assertRaises(ValueError):
                validate_plan(plan)

    def test_warmup_independent_of_match_or_keyframe(self):
        state = {'mode':'live','central_domain':82, 'simulation_evaluation':{'run_id':'trial'},
                 'robots':[{'robot_id':r,'domain':d,'frame_age_s':1.} for r,d in ROBOTS.items()]}
        self.assertTrue(ready(state, 'trial'))
        for field, value in (('mode','synthetic_demo'), ('central_domain',0),('simulation_evaluation',{})):
            self.assertFalse(ready(dict(state, **{field:value}), 'trial'))
        self.assertFalse(ready(state, 'yesterday'))
        state['robots'][1]['frame_age_s'] = 19.
        self.assertFalse(ready(state, 'trial'))

    def test_no_window_until_both_within_position_and_heading_tolerance(self):
        route = Route(simple_plan(), 'trial')
        a, b = (0,0,0), (1,0,1.)
        cmd = route.step(1, dict(rover_a=a,rover_b=b), 100.)
        self.assertEqual(cmd['rover_a'],STOP)
        self.assertEqual(cmd['rover_b'][0],0.)
        self.assertFalse(route.data['windows'])
        route.step(2, dict(rover_a=a,rover_b=(1,0,0)), 101.)
        self.assertEqual(route.data['status'],'dwelling')
        self.assertEqual(route.data['windows'][0]['start_ns'],2)
        self.assertEqual(route.data['windows'][0]['start_monotonic_s'],101.)
        with self.assertRaisesRegex(ValueError, 'regressed'):
            route.step(1, dict(rover_a=a,rover_b=b), 101.1)
        route.finish('cancelled', 'cancelled', 102.)
        self.assertEqual(route.data['finished_monotonic_s'],102.)
        self.assertFalse(route.data['windows'][0]['completed'])
        self.assertEqual(route.step(100, {}, 102.), dict.fromkeys(ROBOTS, STOP))

    def test_first_arrival_drift_requires_reacquiring_pose_before_dwell(self):
        route=Route(simple_plan(),'trial')
        route.step(1, dict(rover_a=(0,0,0), rover_b=(1,0,1)), 100.)
        route.step(2, dict(rover_a=(POS_TOL+.01,0,0), rover_b=(1,0,0)), 101.)
        self.assertFalse(route.data['windows'])
        route.step(3, dict(rover_a=(0,0,0), rover_b=(1,0,0)), 102.)
        self.assertEqual(route.data['windows'][0]['start_ns'],3)

    def test_no_motion_warmup_when_live_recording_has_no_free_slot(self):
        from unittest.mock import MagicMock, patch
        from benchmark_route import coordinator_ready
        state = dict(mode='live', central_domain=82, simulation_evaluation={'run_id':'trial'},
                     robots=[dict(robot_id=r,domain=d,frame_age_s=.2) for r,d in ROBOTS.items()],
                     storage={'managed_runs':11, 'max_runs':10})
        reply = MagicMock(status=200)
        with patch('benchmark_route.http.client.HTTPConnection') as http:
            http.return_value.getresponse.return_value=reply
            reply.read.return_value=json.dumps(state).encode()
            with self.assertRaisesRegex(RuntimeError,'No recording slot'):
                coordinator_ready('trial')
            state['storage']['managed_runs']=10  # includes this run
            reply.read.return_value=json.dumps(state).encode()
            self.assertTrue(coordinator_ready('trial'))

    def test_displacement_and_stall_do_not_label_success(self):
        route = Route(simple_plan(), 'trial')
        route.step(1, dict(rover_a=(0,0,0),rover_b=(1,0,0)), 10.)
        with self.assertRaisesRegex(RuntimeError, 'displaced'):
            route.step(1_000_000_000, dict(rover_a=(1,1,0),rover_b=(1,0,0)), 11.)
        route = Route(simple_plan(), 'trial')
        for stamp in (1, 1_000_000):
            route.step(stamp, dict(rover_a=(0,0,0),rover_b=(20,0,0)), 100.)
        with self.assertRaisesRegex(TimeoutError,'timeout'):
            route.step(400_000_000_000, dict(rover_a=(0,0,0),rover_b=(20,0,0)), 101.)
        self.assertFalse(route.data['windows'])

    def test_pose_stream_is_current_upright_synchronized_and_exclusive_to_run(self):
        data = {'valid':True, 'run_id':'trial','schema':1,'updated_unix':100,
                'last_received_unix':dict.fromkeys(ROBOTS,100.), 'robots':{}}
        for i, robot in enumerate(ROBOTS):
            data['robots'][robot]=[{'stamp_ns':2,'T_world_base':[[1,0,0,i],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]
        self.assertEqual(poses_now(data, 'trial', 101.)[0], 2)
        for mutation in (lambda d:d.update(run_id='prior'), lambda d:d.update(valid=False),
                         lambda d:d['last_received_unix'].update(rover_a=94.),
                         lambda d:d['robots']['rover_b'][0].update(stamp_ns=1_000_000_000),
                         lambda d:d['robots']['rover_b'][0]['T_world_base'][2].__setitem__(2,-1),
                         lambda d:d['robots']['rover_b'][0]['T_world_base'][0].__setitem__(3,.20)):
            modified=copy.deepcopy(data)
            mutation(modified)
            with self.assertRaises(ValueError):
                poses_now(modified, 'trial', 101.)

    def test_full_itinerary_with_sample_and_hold_feedback(self):
        # Synthetic kinematic integration, not Gazebo performance or a mapping score.
        # Sampling model poses every 0.5s intentionally stresses the sidecar loop.
        route=Route({'id':'twin_rooms_v1','phases':itinerary()},'trial')
        poses={r:(x,-2.5,0.) for r,x in CENTERS.items()}
        for i in range(4000):
            dt=.25
            if not i%2:
                observed=poses.copy()
            commands=route.step(int(i*dt*1e9), observed, i*dt+5)
            for r, (v,w) in commands.items():
                self.assertLessEqual(abs(v),MAX_V)
                self.assertLessEqual(abs(w),MAX_W)
                x,y,theta=poses[r]
                poses[r]=(x+dt*v*math.cos(theta),y+dt*v*math.sin(theta),wrap(theta+dt*w))
            self.assertGreater(math.dist(poses['rover_a'][:2],poses['rover_b'][:2]), .45)
            if route.data['status']=='completed':
                break
        self.assertEqual(route.data['status'],'completed')
        self.assertTrue(all(w['completed'] for w in route.data['windows']))
        self.assertEqual([p['id'] for p in itinerary()],[w['id'] for w in route.data['windows']])
        for phase,window in zip(itinerary(),route.data['windows']):
            self.assertGreaterEqual(window['end_ns']-window['start_ns'], phase['dwell_s']*1e9)
            for robot in ROBOTS:
                actual, wanted = window['arrival_xy_yaw'][robot], phase['routes'][robot][-1]
                self.assertLessEqual(math.dist(actual[:2],wanted[:2]), POS_TOL)
                self.assertLessEqual(abs(wrap(actual[2]-wanted[2])), YAW_TOL)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'route.json'
            for _ in range(2):
                save(path,route)
            self.assertEqual([path],list(Path(tmp).iterdir()))
            self.assertLess(path.stat().st_size, 10_000)
            self.assertEqual(json.loads(path.read_text())['status'],'completed')


if __name__ == '__main__':
    unittest.main()
