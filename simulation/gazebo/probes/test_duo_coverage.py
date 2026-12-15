import unittest

import numpy as np

from duo_coverage import Coverage


def pose(dx):
    T = np.eye(4)
    T[0,3] = dx
    return T


def frame(agent, x):
    return dict(robot_id=agent, rgb=np.zeros((300,400,3), np.uint8),
                depth=np.full((300,400),2.,np.float32), T_local_camera=pose(x),
                K=np.array([[200.,0,200],[0,200.,150],[0,0,1.]]))


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.frames = [frame('a',0),frame('b',0),frame('a',0),frame('b',0)]
        self.poses = {(1,0):pose(0),(3,2):pose(0)}

    def fraction(self):
        return Coverage(self.frames,self.poses).fraction((1,0),(3,2))

    def test_repeat_and_disjoint(self):
        self.assertEqual(self.fraction(),1.)
        for f in self.frames[2:]:
            f['T_local_camera'] = pose(5.)
        self.assertEqual(self.fraction(),0.)

    def test_equal_weight_each_way(self):
        for f in self.frames[2:]:
            f['T_local_camera'] = pose(2.)
        self.assertAlmostEqual(self.fraction(),.5,places=3)

    def test_reverse_camera_roles_and_measurement(self):
        self.frames = [frame('a',0),frame('b',1.5),frame('a',1.),frame('b',2.5)]
        self.poses = {(1,0):pose(1.5),(3,2):pose(1.5)}
        expected = self.fraction()
        self.assertIsNotNone(expected)
        self.frames[2:] = self.frames[2:][::-1]
        self.poses[3,2] = pose(-1.5)
        self.assertEqual(self.fraction(),expected)
        self.assertEqual(Coverage(self.frames,self.poses).fraction((3,2),(1,0)),expected)

    def test_missing_depth_and_contradiction_do_not_supply_novelty(self):
        for z in [0.,float('nan'),4.]:
            self.frames[3]['depth'].fill(z)
            self.assertIsNone(self.fraction())
        self.frames[3]['depth'][:20,:30] = 2.
        self.assertIsNone(self.fraction())

    def test_no_use_of_colour_or_local_visibility_holes(self):
        self.frames[2]['depth'][:150] = 0.
        self.frames[3]['rgb'][:] = 255
        self.assertEqual(self.fraction(),1.)

    def test_repeated_frame_and_mixed_agents(self):
        self.assertIsNone(Coverage(self.frames,self.poses).fraction((1,0),(3,0)))
        self.frames[3]['robot_id'] = 'c'
        self.assertIsNone(self.fraction())


if __name__ == '__main__':
    unittest.main()
