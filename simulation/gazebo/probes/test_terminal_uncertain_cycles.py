"""Blind E7 cycle controls: origin choice, trigger cameras, caps and replay cuts."""
import unittest

import numpy as np

from terminal_cycle import ANGLE, LIMIT, Edge
from terminal_sparse_cycles import supports as e6
from terminal_uncertain_cycles import LONG_M, supports
from terminal_uncertainty import CAP_M, cumulative_cost, residuals
from test_terminal_cycle import fleet, pose


OPTICAL = np.array([[1.,0.,0.,0.],[0.,0.,1.,0.],[0.,-1.,0.,0.],[0.,0.,0.,1.]])


def fixture(edges):
    frames,visits = [],[]
    for k,e in enumerate(edges):
        for robot in (e.source,e.target)*2:
            frames.append(dict(robot_id=robot,T_local_camera=pose(6.*k) @ OPTICAL))
            visits.append(k)
    return frames,visits


def loop(size):
    edges = [Edge(i,(i+1)%size,tuple(range(4*i,4*i+4)),pose()) for i in range(size)]
    return edges,*fixture(edges)


def direct(edges,frames):
    """Scalar oracle: rebuild the loop at every camera, no rover-origin shortcut."""
    u = cumulative_cost(frames)
    camera = [f['T_local_camera'] for f in frames]
    steps,costs = [],[]
    for i,e in enumerate(edges):
        a,b = e.frames[2:]
        c = edges[(i+1)%len(edges)].frames[2]
        steps.append(np.linalg.inv(e.T @ camera[a]) @ camera[b])
        steps.append(np.linalg.inv(camera[b]) @ camera[c])
        costs.extend([(0.,0.),(u[b],u[c])])
    measurements = [residuals(np.roll(steps,-k,axis=0),np.roll(costs,-k,axis=0))
                    for k in range(len(steps))]
    d,r,s = np.max(measurements,axis=0)
    return dict(camera=d<=LIMIT and r<=ANGLE,flat=d<=CAP_M and r<=ANGLE,
                wide=d<=LONG_M and r<=ANGLE,
                uncertain=d<=CAP_M and r<=ANGLE and s<=1.,
                long=d<=LONG_M and r<=ANGLE and s<=1.)


class UncertainCycleTests(unittest.TestCase):
    def test_old_arm_unchanged_in_all_replay_subsets(self):
        edges = fleet(4)
        frames,visits = fixture(edges)
        edges.extend(Edge(e.source,e.target,e.frames,pose(.15) @ e.T) for e in list(edges))
        rng = np.random.default_rng(42)
        subsets = {i:set(np.flatnonzero(rng.random(len(edges))<.7)) for i in range(157)}
        subsets['empty'] = set()
        old = e6(edges,subsets,visits)
        for k,r in supports(edges,subsets,visits,frames).items():
            self.assertEqual(r['apart'],old[k]['apart'])
            self.assertLessEqual(r['camera'],r['uncertain'])
            self.assertLessEqual(r['uncertain'],r['flat'])
            self.assertLessEqual(r['uncertain'],r['long'])
            self.assertLessEqual(r['long'],r['wide'])

    def test_every_trigger_camera_must_pass(self):
        # A 0.01 rad residual is below the angle gate with no translation
        # at the rover origin. One 22 m lever arm moves a camera by 22 cm.
        for size in (3,4):
            for root in range(2*size):
                edges,frames,visits = loop(size)
                edges[0].T = pose(theta=.01)
                for i,f in enumerate(frames):
                    dist = 22. if i//4*2+i%2==root else i//4*5.
                    f['T_local_camera'] = pose(dist) @ OPTICAL
                arms = supports(edges,{0:range(size)},visits,frames)[0]
                self.assertEqual(arms['apart'],set(range(size)))
                self.assertFalse(arms['camera'])
                self.assertEqual(arms['flat'],set(range(size)))
                self.assertFalse(direct(edges,frames)['camera'])

    def test_matching_pose_does_not_hide_different_trigger_camera(self):
        edges,frames,visits = loop(3)
        edges[0].T = pose(theta=.01)
        for i in (0,2):
            frames[i]['T_local_camera'] = pose(17.) @ OPTICAL
        frames.append(dict(robot_id=0,T_local_camera=pose(19.) @ OPTICAL))
        visits.append(visits[2])
        edges.append(Edge(0,1,(0,1,12,3),edges[0].T))
        r = supports(edges,{0:range(4)},visits,frames)[0]
        self.assertEqual(r['apart'],{0,1,2,3})
        self.assertEqual(r['camera'],{0,1,2})

    def test_scalar_camera_oracle_including_reverse_receipts(self):
        rng = np.random.default_rng(66)
        for size in (3,4):
            for _ in range(24):
                edges,frames,visits = loop(size)
                for e in edges:
                    e.T = pose(*rng.normal(0.,(.09,.09,.014)))
                expected = direct(edges,frames)
                for i in range(1,len(edges),2):
                    e = edges[i]
                    a,b,c,d = e.frames
                    edges[i] = Edge(e.target,e.source,(b,a,d,c),np.linalg.inv(e.T))
                result = supports(edges,{0:range(size)},visits,frames)[0]
                for arm,passed in expected.items():
                    self.assertEqual(result[arm],set(range(size)) if passed else set())

    def test_uncertainty_does_not_excuse_vertical_error_or_excess_rotation(self):
        edges,frames,visits = loop(3)
        edges[0].T[2,3] = .25
        arms = supports(edges,{0:range(3)},visits,frames)[0]
        self.assertTrue(arms['flat'])
        self.assertFalse(arms['uncertain'])
        self.assertFalse(arms['long'])
        edges[0].T = pose(theta=ANGLE+.00001)
        self.assertFalse(any(supports(edges,{0:range(3)},visits,frames)[0].values()))

    def test_long_baselines_do_not_override_caps(self):
        # A long horizontal baseline makes the propagated lateral gate
        # permissive enough to test both hard distance caps in isolation.
        edges,frames,visits = loop(3)
        for i,f in enumerate(frames):
            f['T_local_camera'] = pose(100.*(i//4)) @ OPTICAL
        for d in (.499,.501,1.999,2.001):
            edges[0].T = pose(y=d)
            arms = supports(edges,{0:range(3)},visits,frames)[0]
            self.assertFalse(arms['camera'])
            self.assertEqual(bool(arms['flat']),d<=.5)
            self.assertEqual(bool(arms['uncertain']),d<=.5)
            self.assertEqual(bool(arms['long']),d<=2.)

    def test_reused_visit_in_first_fit_and_missing_link(self):
        edges,frames,visits = loop(4)
        self.assertFalse(any(supports(edges,{0:range(3)},visits,frames)[0].values()))
        visits[0] = visits[15]
        self.assertFalse(any(supports(edges,{0:range(4)},visits,frames)[0].values()))
        with self.assertRaises(ValueError):
            supports(edges,{0:range(4)},visits[:-1],frames)
