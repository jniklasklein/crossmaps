import unittest

import numpy as np

import s3e_range as experiment
from s3e_distances import estimates
from test_s3e_replay import view


class TestRange(unittest.TestCase):
    def test_patch_estimate_needs_five_measurements_and_an_interior_pixel(self):
        z = np.zeros((8,8),dtype=np.float32)
        z[1:4,1:4] = [[np.nan,20,30],[np.inf,90,90],[0,0,120]]
        pixels = np.array([[2,2],[0,0],[6,6]])
        np.testing.assert_allclose(estimates(dict(depth=z),pixels),[90,np.nan,np.nan])

    def test_strict_depth_caps_and_unchanged_patch_spread(self):
        f = view(1, 'rover_a', 0.)
        points = np.array([[i*10,10] for i in range(1,10)])
        for i,z in enumerate([8.,12.,16.,24.,.15,2.,120.,np.inf,np.nan],1):
            f['depth'][:,i*10-5:i*10+5] = z
        f['depth'][:,61] = 2.2
        for n, cap in enumerate(experiment.CAPS):
            with self.subTest(cap=cap), experiment._range(cap):
                _,inside,stable = experiment.e9._depth_masks(f, points)
                extra = [cap is None,False,False]
                self.assertEqual(inside.tolist(), [i<n for i in range(4)] + [False,True] + extra)
                self.assertEqual(stable.tolist(), [i<n for i in range(4)] + [False,False] + extra)
                cloud,_ = experiment.geometry.depth_points(f['depth'],f['K'],stride=1)
                expected = [2.,2.2,*experiment.CAPS[:n]]
                if cap is None:
                    expected.append(120.)
                np.testing.assert_allclose(np.unique(cloud[:,2]), expected)

    def test_scope_and_error_cleanup(self):
        old = experiment.geometry._backproject_pixels
        native = experiment.geometry.depth_points
        masks = experiment.e9._depth_masks
        with self.assertRaisesRegex(RuntimeError,'injected error'):
            with experiment._range(24):
                self.assertIsNot(old, experiment.geometry._backproject_pixels)
                raise RuntimeError('injected error')
        self.assertIs(old,experiment.geometry._backproject_pixels)
        self.assertIs(native,experiment.geometry.depth_points)
        self.assertIs(masks,experiment.e9._depth_masks)
        with self.assertRaises(ValueError), experiment._range(50):
            pass

    def test_control_equals_native_and_far_surface_unlocks_fits(self):
        frames = [view(i,r,0.) for i,r in enumerate(('rover_a','rover_b'))]
        for frame in frames:
            frame['depth'][:] = 10.
        expected = experiment.e9.replay(frames,workers=1)
        arms = dict(experiment.sweep(frames,workers=1))
        self.assertEqual(arms[8],expected)
        self.assertEqual(arms[8]['results']['full']['verified'],0)
        for cap in (12,16,24,None):
            self.assertEqual(arms[cap]['results']['full']['verified'],1)
            self.assertEqual(arms[cap]['all_observations']['verified'],1)
            self.assertGreater(arms[cap]['all_observations']['depth_audit']['totals']['stable'],0)
            # A single verified pair is not a two-view certificate.
            self.assertFalse(any(arms[cap]['results']['full']['picks'].values()))
        self.assertEqual(experiment.e9.replay(frames,workers=1),expected)

    def test_geometry_only_without_features(self):
        frames = [view(i,'rover_a',0.) for i in range(2)]
        for f in frames:
            del f['global_descriptor']
            f['depth'][:] = 14.
        arms = dict(experiment.sweep(frames,workers=2,geometry_only=True))
        self.assertEqual([row['local']['rover_a']['verified'] for row in arms.values()],[0,0,1,1,1])


if __name__ == '__main__':
    unittest.main()
