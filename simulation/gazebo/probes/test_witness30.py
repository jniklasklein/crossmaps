"""Pair-local contradiction and abstention have different consequences."""
import json
import unittest

import numpy as np

from collab_witness30 import assess


def plane():
    return dict(rgb=np.full((192,224,3), 80, np.uint8),
                depth=np.full((192,224), 2., np.float32),
                K=np.array([[160.,0.,112.],[0.,160.,96.],[0.,0.,1.]]))


def paint():
    view = plane()
    view['rgb'][:65] = [180,90,35]
    return view


def pattern(seed):
    view = plane()
    cells = np.random.default_rng(seed).integers(0,2,(24,28))
    view['rgb'][:] = (15+155*cells.repeat(8,0).repeat(8,1))[...,None]
    return view


class WitnessTest(unittest.TestCase):
    def measure(self, a, b, pose=None):
        pose = np.eye(4) if pose is None else pose
        row = assess(a,b,pose)
        reverse = assess(b,a,np.linalg.inv(pose))
        json.dumps(row, allow_nan=False)
        for key in ('veto','ambiguous','reason','span_m','patterns'):
            self.assertEqual(row[key],reverse[key])
        self.assertFalse(row['veto'] and row['ambiguous'])
        return row

    def test_featureless_plane_is_uncertain_not_contradictory(self):
        row = self.measure(plane(),plane())
        self.assertTrue(row['ambiguous'])
        self.assertEqual(row['reason'],'planar_only')
        self.assertFalse(row['veto'])

    def test_broad_shift_vs_single_prop(self):
        row = self.measure(plane(),paint())
        self.assertTrue(row['veto'])
        self.assertEqual(row['reason'],'chroma_conflict')
        view = plane()
        view['rgb'][50:100,100:150] = [180,90,35]
        self.assertFalse(self.measure(plane(),view)['veto'])

    def test_exposure_and_white_balance(self):
        a = paint()
        b = paint()
        b['rgb'][:] = b['rgb']*[.55,.8,1.3]
        self.assertFalse(self.measure(a,b)['veto'])

    def test_occlusion_and_absent_depth(self):
        b = paint()
        b['depth'][:65] = 1.
        self.assertFalse(self.measure(plane(),b)['veto'])
        for value in (0., np.inf, np.nan):
            b['depth'][:] = value
            row = self.measure(plane(),b)
            self.assertFalse(row['veto'])
            self.assertEqual(row['reason'],'sparse')

    def test_high_contrast_patterns_need_two_directions(self):
        row = self.measure(pattern(3),pattern(4))
        self.assertTrue(row['veto'])
        self.assertEqual(row['reason'],'pattern_conflict')
        self.assertEqual(row['patterns'],2)

    def test_small_registration_residual_is_not_a_pattern_conflict(self):
        a, b = pattern(8),pattern(8)
        b['rgb'][:,1:] = a['rgb'][:,:-1]
        self.assertFalse(self.measure(a,b)['veto'])

    def test_geometry_aligns_different_image_regions(self):
        a = pattern(5)
        b = plane()
        # 0.4 m rightward maps to 32 pixels at this depth.
        b['rgb'][:,32:] = a['rgb'][:,:-32]
        pose = np.eye(4)
        pose[0,3] = .4
        self.assertFalse(self.measure(a,b,pose)['veto'])

    def test_nonplanar_depth_not_deferred(self):
        a = plane()
        for i in range(5):
            a['depth'][:,i*44:(i+1)*44] = 1.+i*.25
        row = self.measure(a,a)
        self.assertFalse(row['veto'])
        self.assertFalse(row['ambiguous'])
        self.assertEqual(row['reason'],'no_conflict')
