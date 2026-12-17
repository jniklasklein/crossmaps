"""Synthetic, packet-local tests of E30 geometry support."""
import unittest

import numpy as np

from collab_landmarks30 import consistency, landmarks
from collab_scene_pipeline import pack, unpack


IDENTITY = np.eye(4)
CENTERS = np.array([[-.65,-.3,1.], [.52,-.22,1.], [-.40,.5,1.], [.50,.4,1.]])


def camera(centers=CENTERS, labels=None, depth=1., color=(80,100,150)):
    offsets = np.mgrid[-4:5,-4:5].reshape(2,-1).T * .02
    parts = [dict(points_camera=c + np.column_stack((offsets, np.zeros(len(offsets)))),
                  quality=1., entity_id=label)
             for label,c in zip(labels or range(len(centers)), centers)]
    return dict(rgb=np.full((180,180,3), color, dtype='u1'),
                depth=np.full((180,180), depth, dtype='f4'), surfaces=parts,
                K=np.array([[90.,0.,90.],[0.,90.,90.],[0.,0.,1.]]),
                T_local_camera=IDENTITY)


def decode(*args, **kwargs):
    return landmarks(unpack(*pack(camera(*args, **kwargs))))


class SpatialSupport(unittest.TestCase):
    def test_owner_names_never_match_across_views(self):
        a = decode()
        b = decode(labels=['other'+str(i) for i in range(4)])
        self.assertAlmostEqual(consistency(a,b,IDENTITY),consistency(a,a,IDENTITY))
        self.assertGreater(consistency(a,b,IDENTITY), .65)

    def test_do_not_count_several_parts_as_independent_neighbors(self):
        a = decode()
        b = decode(labels=[42]*4)
        single = decode(CENTERS[:1])
        self.assertAlmostEqual(consistency(a,b,IDENTITY),consistency(a,single,IDENTITY))
        self.assertAlmostEqual(consistency(b,a,IDENTITY),consistency(a,single,IDENTITY))
        self.assertGreater(consistency(a,a,IDENTITY),consistency(a,b,IDENTITY))

    def test_no_support_without_depth_or_consistent_appearance(self):
        a = decode()
        self.assertEqual(consistency(a,decode(depth=1.5),IDENTITY), 0.)
        self.assertEqual(consistency(decode(depth=np.nan),a,IDENTITY), 0.)
        self.assertEqual(consistency(a,decode(color=(220,20,20)),IDENTITY), 0.)
        self.assertEqual(consistency(a,landmarks({}),IDENTITY), 0.)

    def test_local_camera_transform_direction_and_missing_part(self):
        t = IDENTITY.copy()
        t[0,3] = .15
        a = decode()
        b = decode(CENTERS[:3]+[.15,0.,0.])
        right = consistency(a,b,t)
        self.assertGreater(right, .5)
        self.assertAlmostEqual(right,consistency(b,a,np.linalg.inv(t)))
        self.assertLess(consistency(a,b,np.linalg.inv(t)), .1)
        self.assertLess(right,consistency(a,a,IDENTITY))


if __name__ == '__main__':
    unittest.main()
