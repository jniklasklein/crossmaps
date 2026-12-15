"""Tests for motion-only disjoint twin grading, no simulator required."""
import unittest
import numpy as np

from dense_twins import envelope, lower_bound, twin


class TestMovingBound(unittest.TestCase):
    def test_constant_speed_reachability(self):
        poses = np.repeat(np.eye(4)[None],3,axis=0)
        poses[:,0,3] = [0,.5,1.5]
        # At time zero we have 15 cm timing and 20 cm mount + arrival
        # slack. Four seconds later direct speed bound is looser than
        # the conservative sum of step lengths.
        actual = envelope(poses,[0,2e9,4e9],0,.2,0.)
        np.testing.assert_allclose(actual,[.35,.85,1.85])

    def test_concentrated_error_permitted(self):
        poses = np.repeat(np.eye(4)[None],3,axis=0)
        actual = envelope(poses,[0,5e9,10e9],0,.2,.1)
        np.testing.assert_allclose(actual,[.35,.35+np.sqrt(2)*.1,.55])

    def test_invalid_timing_and_error(self):
        poses = np.repeat(np.eye(4)[None],2,axis=0)
        for times,error in (([0,0],.1),([0,5e9],float('nan')),([0,5e9],-.2)):
            with self.assertRaises(ValueError):
                envelope(poses,times,0,.2,error)

    def test_guard_does_not_infer_true_alignment(self):
        ref = twin.Reference()
        ref.update(a=None,b=None)
        ref.guards = dict(a=(np.array([-4.5,0]),3.),b=(np.array([4.5,0]),4.))
        T = np.eye(4)
        T[0,3] = 1.
        self.assertAlmostEqual(lower_bound(ref,['a','b'],T),1.)
        self.assertEqual(twin.grade(ref,'a','b',dict(ok=True,T_target_source=T)),'wrong')
        T[0,3] = 9.
        self.assertEqual(lower_bound(ref,['a','b'],T),0.)
        self.assertEqual(twin.grade(ref,'a','b',dict(ok=True,T_target_source=T)),'unscored')
