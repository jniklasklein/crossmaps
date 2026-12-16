"""Small blind controls for the height-graph verifier, without raw archives."""
import unittest

import numpy as np

from graph_structure19 import Structure, _Graph, _assess, _nodes


class HeightGraph(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[-7.,0.],[-5.,-4.],[-1.,2.],[0.,0.],[1.,4.],
                            [2.,-3.],[4.,1.],[5.,7.],[6.,-1.],[8.,3.]])
        self.a = self.graph(self.xy)
        self.T = np.eye(4)

    @staticmethod
    def graph(p, code=0b10110100):
        return _Graph(p,np.full(len(p), code, dtype=np.uint8))

    def test_opposite_poses_direction_and_seed_immutability(self):
        self.T[:2,:2] *= -1
        self.T[:2,3] = [2.,1.]
        seed = self.T.copy()
        source = self.graph((self.xy-self.T[:2,3]) @ self.T[:2,:2])
        self.assertTrue(_assess(self.a,source,self.T)['ok'])
        np.testing.assert_array_equal(self.T,seed)
        wrong = self.T.copy()
        wrong[0,3] += .28
        self.assertEqual(_assess(self.a,source,wrong)['reason'],'disagree')

    def test_height_mismatch(self):
        self.assertEqual(_assess(self.a,self.graph(self.xy,0b01001011),self.T)['reason'],
                         'profiles')

    def test_wall_and_repeated_layout(self):
        wall = self.graph(np.column_stack([np.arange(12),np.zeros(12)]))
        self.assertEqual(_assess(wall,wall,self.T)['reason'],'span')
        repeated = self.graph(np.vstack((self.xy,self.xy+[2.5,0.])))
        self.assertEqual(_assess(repeated,self.a,self.T)['reason'],'ambiguous')

    def test_ground_canopy_single_height_and_seed_vicinity_excluded(self):
        z = [-.4, .1, .6, 3.2]
        xyz = np.repeat([[x, .1, h] for x in [.1,2.1,3.1] for h in z], 5, axis=0)
        xyz = xyz[~((xyz[:,0]==3.1)&(xyz[:,2]==.6))]
        graph = _nodes(xyz,[dict(xy=[0.,0.])])
        np.testing.assert_allclose(graph.xy,[[2.1,.1]])
        empty = _nodes(np.empty((0,3)),[])
        self.assertFalse(_assess(empty,self.a,self.T)['ok'])

    def test_validation(self):
        witness = Structure.__new__(Structure)
        witness.owners = {'a':0, 'b':1}
        witness.graphs = {'a':self.a,'b':self.a}
        with self.assertRaises(ValueError):
            witness.assess('a','a',self.T)
        for t in (np.eye(3), np.diag([1,-1,1,1]), np.full((4,4),np.inf)):
            with self.assertRaises(ValueError):
                witness.assess('a','b',t)


if __name__=='__main__':
    unittest.main()
