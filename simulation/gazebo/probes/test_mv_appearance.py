import unittest

import numpy as np

from mv_appearance import DIM, comparison, decode, encode, witness


def view():
    pose = np.eye(4)
    pose[0,3] = 4.
    surface = dict(dino=np.eye(2,DIM)[0],points_camera=np.array([
        [0.,.1,.1],[0.,-.1,.4],[0.,.04,.8],[2.,-.8,.2]]))
    return dict(T_local_camera=pose,surfaces=[surface])


def obj():
    return dict(ids=[0,1],cloud=np.array([[4.,0.],[4.,0.]]),width=.20)


class AppearanceTest(unittest.TestCase):
    def test_local_center_not_origin(self):
        frame = view()
        self.assertIsNone(witness(frame,np.zeros(2),.2))
        np.testing.assert_array_equal(witness(frame,np.array([4.,0.]),.2),
                                      frame['surfaces'][0]['dino'])

    def test_floor_and_broad_mask_do_not_count(self):
        frame = view()
        nearby = np.array([4.,0.])
        mask = frame['surfaces'][0]
        mask['points_camera'][:,2] = -.42
        self.assertIsNone(witness(frame,nearby,.2))
        frame = view()
        mask = frame['surfaces'][0]
        mask['points_camera'] = np.vstack([mask['points_camera'],np.ones((4,3))])
        self.assertIsNone(witness(frame,nearby,.2))

    def test_equal_view_weight_not_equal_fragment_weight(self):
        a,b = view(),view()
        a['surfaces'] *= 8
        b['surfaces'][0]['dino'] = np.eye(2,DIM)[1]
        objects = [obj()]
        payload = encode([a,b],objects)
        support,desc = decode(payload,objects)
        self.assertEqual(len(payload),8+4+DIM*2)
        self.assertEqual(support.tolist(),[2])
        np.testing.assert_allclose(desc[0,:2],np.ones(2)/np.sqrt(2))

    def test_wire_and_missing_support(self):
        a,b = view(),view()
        b['surfaces'][0].update(recognition_only=True)
        objects = [obj()]
        payload = encode([a,b],objects)
        support,_ = decode(payload,objects)
        self.assertEqual(support.tolist(),[1])
        with self.assertRaises(ValueError):
            decode(payload[:-1],objects)
        with self.assertRaises(ValueError):
            decode(payload,[])
        with self.assertRaises(ValueError):
            encode([a,b],[dict(obj(),ids=[0,0])])

    def test_overlap_and_unknowns(self):
        v = (np.array([2,0,1]),np.eye(3))
        best,rival = [(0,0),(2,2)],[(0,0),(0,2)]
        one = comparison([v,v],best,rival,1)
        self.assertEqual(one['best']['passing'],2)
        self.assertEqual(one['shared']['total'],1)
        self.assertEqual(one['rival_only']['passing'],0)
        self.assertEqual(one['remainder']['total'],6)
        self.assertEqual(one['remainder']['scored'],1)
        two = comparison([v,v],best,rival,2)
        self.assertEqual(two['best']['scored'],1)
        self.assertIsNone(two['remainder']['median'])
