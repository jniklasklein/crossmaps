import tempfile
from pathlib import Path
import subprocess
import unittest

import numpy as np
from graph_proposal19 import align
from graph_rules19 import rigid, triangles, transform, quality
from graph_score19 import check_tracks


class Registration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.lib = Path(cls.folder.name)/'edges.so'
        subprocess.run(['c++','-std=c++17','-O2','-fPIC','-shared',
                        str(Path(__file__).with_name('graph_edges19.cpp')),
                        '-o',str(cls.lib)],check=True)

    def test_reverse(self):
        points = np.array([[-6,4],[5,4],[0,-3],[-4,-3],[7,2],[-2,7]],float)
        a = np.column_stack((points,np.arange(6)*.1,np.ones((6,2))))
        b = a.copy()
        b[:,:2] = [3.,1.]-points
        b[:,2] -= .35
        row = align(self.lib,[a,b],[(0,1)],True)[0]
        self.assertTrue(quality(row))
        T = transform(row)
        np.testing.assert_allclose(T[:3,3],[3,1,.35],atol=1e-7)
        np.testing.assert_allclose(T[:2,:2],-np.eye(2),atol=1e-7)
        self.assertTrue(triangles(a[:,:2],b[:,:2],T))
        self.assertFalse(triangles(a[:5,:2],b[:5,:2],T))

    def test_collinear(self):
        a = np.zeros((8,5))
        a[:,0] = np.arange(8)*3
        self.assertFalse(quality(align(self.lib,[a,a],[(0,1)],False)[0]))

    def test_unmatched_and_invalid(self):
        a = np.zeros((2,5))
        self.assertEqual(0,align(self.lib,[a,a],[(0,1)],True)[0,5])
        with self.assertRaises(ValueError):
            align(self.lib,[a,a],[(0,2)],True)
        with self.assertRaises(ValueError):
            align(self.lib,[np.zeros((41,5)),a],[(0,1)],True)

    def test_contradicted_edge(self):
        x = np.array([[0,0],[1,0],[2,5],[2,2],[4,2]],float)
        y = 4-x
        self.assertTrue(rigid(x,y))
        y[1,0] += .2
        self.assertFalse(rigid(x,y))

    def test_shared_tracks(self):
        a = ({0,1,2,3},{1,2,3,4})
        self.assertFalse(check_tracks(a,a))
        self.assertFalse(check_tracks(a,({4,5,6},{1,2,3,5})))
        self.assertTrue(check_tracks(a,({0,1,4,5},{1,2,5,6})))


if __name__=='__main__':
    unittest.main()
