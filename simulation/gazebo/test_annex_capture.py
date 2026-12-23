"""Offline route and telemetry invariants. No ROS, Gazebo or rendering."""
import unittest
from unittest.mock import patch

import numpy as np

import annex_capture as capture


class SurveyTests(unittest.TestCase):
    def setUp(self):
        kinds = ['reference'] + ['similar','varied'] * 8
        self.rooms = [dict(id=i, kind=kind,
                           poses=[[i*5+x,1.,1.5] for x in (-1.5,-.5,.5,1.5)])
                      for i,kind in enumerate(kinds)]

    def test_fixed_order_and_separate_banks(self):
        route = list(capture.survey(self.rooms))
        expected = [('rover_b',0,i) for i in range(8)]
        expected += [('rover_a',0,i) for i in range(12)]
        expected += [('rover_b',room,i) for room in range(1,17) for i in range(4)]
        self.assertEqual([(r,room['id'],i) for r,room,i,_ in route], expected)
        self.assertEqual(len({pose.tobytes() for *_,pose in route}),len(route))
        again = list(capture.survey(self.rooms))
        np.testing.assert_array_equal([row[3] for row in route],[row[3] for row in again])

    def test_distinct_approaches_and_same_distractor_motion(self):
        route = [pose for *_,pose in capture.survey(self.rooms)]
        self.assertTrue(np.all(np.diff([p[0,3] for p in route[:8]])>0))
        self.assertTrue(np.all(np.diff([p[0,3] for p in route[8:20]])<0))
        self.assertTrue(all(.76 <= p[1,3] <= .9 for p in route[8:20]))
        for pose in route:
            np.testing.assert_allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(pose[:3,:3]),1.)
        for offset in range(20,len(route),4):
            block = route[offset:offset+4]
            relative = [np.linalg.inv(block[0]) @ p for p in block]
            reference = [np.linalg.inv(route[20]) @ p for p in route[20:24]]
            np.testing.assert_allclose(relative,reference,atol=1e-12)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.streams = capture.Streams()
        self.robot = 'rover_a'
        self.stamp = 8_000_000_000
        self.target = capture.transform(.5,1.,1.5)
        self.pair = (object(),object())
        self.streams.latest[self.robot] = (self.stamp,self.pair)
        self.streams.calibration[self.robot] = np.eye(3)
        self.streams.log[self.robot] = self.log(-500,-100,50)

    def log(self,*times_ms):
        return [(self.stamp+dt*1_000_000, self.target.copy()) for dt in times_ms]

    def expect_timeout(self):
        # Exactly one pass over the buffered measurements. No real sleeps.
        with patch.object(capture,'time') as clock, patch.object(self.streams.cond,'wait'):
            clock.monotonic.side_effect = [0.,.1,2.]
            with self.assertRaises(TimeoutError):
                self.streams.capture(self.robot,self.target,1.)

    def test_stable_bracket_returns_measurement_not_command(self):
        poses = self.log(-700,-400,0,100,250)
        poses[0][1][0,3] += 1.
        poses[-1][1][0,3] += 1.
        poses[-2][1][0,3] += 1e-6
        self.streams.log[self.robot] = poses
        stamp,pair,K,measured = self.streams.capture(self.robot,self.target,1.)
        self.assertEqual(stamp,self.stamp)
        self.assertIs(pair,self.pair)
        np.testing.assert_array_equal(K,np.eye(3))
        np.testing.assert_array_equal(measured,poses[-2][1])
        self.assertFalse(np.array_equal(measured,self.target))

    def test_short_stale_and_future_pose_coverage_rejected(self):
        for times in ((-399,50), (-500,-1), (-500,201), (-651,5), (10,110)):
            with self.subTest(times=times):
                self.streams.log[self.robot] = self.log(*times)
                self.expect_timeout()

    def test_intermediate_motion_blocks_even_matching_endpoints(self):
        self.streams.log[self.robot][1][1][1,3] += .005
        self.expect_timeout()

    def test_other_rover_cannot_fill_missing_inputs(self):
        for store in (self.streams.latest,self.streams.calibration,self.streams.log):
            store['rover_b'] = store.pop(self.robot)
            self.expect_timeout()
            store[self.robot] = store.pop('rover_b')

    def test_reader_failure_propagates_even_with_buffered_measurements(self):
        self.streams.error = OSError('capture dropped')
        with self.assertRaisesRegex(OSError,'capture dropped'):
            self.streams.capture(self.robot,self.target,1.)


if __name__ == '__main__':
    unittest.main()
