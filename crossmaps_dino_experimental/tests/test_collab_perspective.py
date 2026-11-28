import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from collab_geometry import verify_rgbd
from collab_perspective import _original, _rectify, perspective_matches


def oblique(yaw_deg):
    h,w=240,320
    K=np.array([[240.,0.,160.],[0.,240.,120.],[0.,0.,1.]])
    y,x=np.mgrid[:h,:w]
    yaw=math.radians(yaw_deg)
    z=2.5/(math.sin(yaw)*(x-160)/240+math.cos(yaw))
    return dict(rgb=np.zeros((h,w,3),np.uint8),depth=z.astype(np.float32),K=K)


class PerspectiveProposalTests(unittest.TestCase):
    def test_normals_from_each_own_capture_and_original_camera_coordinates(self):
        a,b=oblique(-21),oblique(19)
        va,vb=_rectify(a),_rectify(b)
        self.assertAlmostEqual(va[2],-21,places=2)
        self.assertAlmostEqual(vb[2],19,places=2)
        pts=np.array([(x,y) for x in range(112,185,16) for y in range(96,145,16)],float)
        warp=lambda x,H: _original(x,np.linalg.inv(H))
        # Same underlying points rediscovered by the native and the rectified
        # feature family must be single votes, in original calibrated pixels.
        with patch('collab_perspective.visual_matches',
                   return_value=(warp(pts,va[1]),warp(pts+3,vb[1]),{})):
            p,q,m=perspective_matches(a,b,(pts,pts+3,{}))
        np.testing.assert_allclose(p,pts,atol=1e-5)
        np.testing.assert_allclose(q,pts+3,atol=1e-5)
        self.assertEqual(m['visual_matches'],len(pts))

    def test_missing_depth_and_frontal_views_abstain(self):
        a,b=oblique(0),oblique(0)
        self.assertEqual(len(perspective_matches(a,b,((),(),{}))[0]),0)
        a=oblique(25)
        a['depth'].fill(np.nan)
        self.assertIsNone(_rectify(a))
        self.assertEqual(len(perspective_matches(a,b,((),(),{}))[0]),0)

    def test_not_invoked_for_untextured_or_default_pairs(self):
        a,b=oblique(-20),oblique(20)
        with patch('collab_perspective.perspective_matches',side_effect=AssertionError('unexpected extra work')):
            for mode in ('auto','perspective'):
                self.assertFalse(verify_rgbd(a,b,matcher_mode=mode)['ok'])

    def test_successful_or_contradicted_seed_ends_the_search(self):
        a,b=oblique(-20),oblique(20)
        dummy=dict(ok=True,T_target_source=np.eye(4),_seed_indices=np.array([],int))
        for final in (dict(ok=False,reason='mutually_observed_free_space_conflict'),
                      dict(ok=True,reason='rgbd_verified',T_target_source=np.eye(4),
                           translation_sigma=.1,rotation_sigma=.1)):
            with patch('collab_geometry._seed_from_matches',return_value=({},dict(dummy))), \
                 patch('collab_geometry._verify_seed',return_value=dict(final)), \
                 patch('collab_perspective.perspective_matches',side_effect=AssertionError('searched past veto')):
                self.assertEqual(verify_rgbd(a,b,matcher_mode='perspective')['ok'],final['ok'])
