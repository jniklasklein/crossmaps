import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mv_roman_landmarks import fit, rotation, detect, clusters
from mv_roman_graph import proposal, packet, decode, evaluate, sidewalk
from mv_roman_score import flat, scores


def track(x,y):
    return dict(xy=np.array([x,y],float),width=.24,height=1.35)


def street():
    return [track(x,y) for x,y in [(0,0),(2,5),(11,4),(12,11),(24,9),(31,12)]]


def floor():
    K = np.array([[200.,0.,160.],[0.,200.,110.],[0.,0.,1.]])
    T = np.eye(4)
    T[:3,:3] = [[1,0,0],[0,0,1],[0,-1,0]]
    T[2,3] = .42
    depth = np.zeros((240,320),np.float32)
    y = np.arange(111,240)
    depth[y] = 200*.42/(y[:,None]-110)
    return dict(T_local_camera=T,K=K,depth=depth,rgb=np.zeros((240,320,3),np.uint8))


class LandmarkTest(unittest.TestCase):
    def test_rigid_fit(self):
        points = np.array([t['xy'] for t in street()])
        R = rotation(2.6)
        t = [2.,5.]
        g,v = fit(points,points@R.T+t)
        np.testing.assert_allclose(g,R)
        np.testing.assert_allclose(v,t)
        with self.assertRaises(ValueError):
            fit(points[:1],points[:1])

    def test_proposal_opposite(self):
        first = street()
        second = [track(*(-x['xy']+[7.,-4.])) for x in reversed(first)]
        result = proposal(first,second)
        self.assertTrue(result['accepted'])
        self.assertEqual(len(result['best']['pairs']),6)
        np.testing.assert_allclose(result['best']['t'],[7.,-4.])

    def test_ambiguous_line_or_repeated_layout(self):
        line = [track(3*i,0) for i in range(6)]
        self.assertFalse(proposal(line,line)['accepted'])
        alt = street()+[track(*(x['xy']+[100.,0])) for x in street()]
        self.assertFalse(proposal(street(),alt)['accepted'])

    def test_missing_tracks(self):
        self.assertFalse(proposal([],[])['accepted'])
        self.assertFalse(proposal(street()[:4],street())['accepted'])

    def test_floor_alone_not_an_object(self):
        frame = floor()
        actual = sidewalk(frame)
        self.assertAlmostEqual(actual['height'],.42,places=4)
        self.assertEqual(detect(frame),[])
        frame['depth'][:] = 0.
        self.assertIsNone(sidewalk(frame))

    def test_multi_view_support_required(self):
        frame = floor()
        frame['depth'][:,150:170] = 2.
        self.assertEqual(len(detect(frame)),1)
        self.assertEqual(clusters([frame]),[])
        self.assertEqual(clusters([frame,frame]),[])
        other = dict(frame,T_local_camera=frame['T_local_camera'].copy())
        other['T_local_camera'][0,3] += .2
        self.assertEqual(len(clusters([frame,other])),1)

    def test_packet_budget(self):
        blob = packet(dict(objects=[],anchors={}))
        self.assertIn('primary',evaluate([blob,blob],2*len(blob)))
        self.assertEqual(evaluate([blob,blob],2*len(blob)-1)['skipped'],'budget')
        self.assertEqual(decode(blob),dict(objects=[],anchors={}))

    def test_submap_leveling(self):
        T = np.eye(4)
        T[:3,:3] = Rotation.from_euler('ZYX',[2.,.13,-.32]).as_matrix()
        T[:3,3] = [1.,2.,3.]
        U = flat(T)
        np.testing.assert_allclose(U[:2,:2],rotation(2.))
        np.testing.assert_allclose(U[:3,3],T[:3,3])
        self.assertEqual(U[2,2],1.)

    def test_camera_support_not_counted_twice(self):
        T = np.eye(4)
        T[0,3] = .4
        frames = [dict(id=k,T_local_camera=np.eye(4)) for k in ('a','b')]
        arms = scores([dict(ids=['a','b'],coarse=T,map_coarse=T)],frames,
                      {'reference':dict(a=np.eye(4),b=np.eye(4))})
        self.assertEqual(arms['reference_coarse']['scored'],1)
        self.assertEqual(arms['reference_coarse']['within_10cm_5deg'],0)
        self.assertEqual(arms['reference_coarse']['within_1m_5deg'],1)
        self.assertEqual(scores([dict(ids=['a','b'],coarse=T)],frames,
                                {'reference':dict(a=None,b=np.eye(4))}),{})
