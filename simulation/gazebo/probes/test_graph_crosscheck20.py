import unittest

import numpy as np

from graph_blind20 import combine, errors, variants
from graph_corners20 import reciprocal
from graph_reverse20 import propose, upright_check
from graph_score20 import checked


class CrossCheckTests(unittest.TestCase):
    def test_tiled_reciprocal_best(self):
        x = np.eye(4,dtype=np.float32)
        y = x[[2,0,1]]
        np.testing.assert_array_equal(reciprocal(x,y,tile=2),
                                      [[0,1,1],[1,2,1],[2,0,1]])
        np.testing.assert_array_equal(reciprocal(x,y,tile=10),reciprocal(x,y,tile=1))

    def test_duplicate_corners_one_vote(self):
        x = np.ones((3,1),np.float32)
        self.assertEqual(len(reciprocal(x,x)),1)

    def test_transform_direction_and_capture_guard(self):
        x = np.array([[1.,0,0],[3,4,0],[0,6,0],[-1,1,0],[3,3,0]])
        y = x @ np.array([[0,1,0],[-1,0,0],[0,0,1]])+[2.,1.,0.]
        ids = np.array([3,3,8,7,5])
        T,keep,_ = propose(y,x,ids,ids,np.ones(5))
        np.testing.assert_allclose(x@T[:3,:3].T + T[:3,3],y,atol=1e-8)
        self.assertEqual(len(keep),5)
        self.assertIsNone(propose(y,x,ids,ids*0,np.ones(5)))

    def test_landmark_span_and_dimensions(self):
        x = np.array([[0.,0,0,.4,1.],[5,0,0,.3,1.2]])
        self.assertEqual(upright_check(x,x,np.eye(4)),(2,5.))
        y = x.copy()
        y[1,4] += .9
        self.assertEqual(upright_check(x,y,np.eye(4)),(1,0.))

    def test_append_only(self):
        self.assertEqual(checked({0:'old'},{0:'new',1:'novel'},{0,1}),{0:'old',1:'novel'})

    def test_channels_never_cross_vote(self):
        requests = [('a','p'),('b','q'),('c','r')]
        a,b,c = requests
        lanes = dict(old=(3,0,{a:1,b:2,c:3},[(b,c)]),
                     new=(3,0,{a:4,b:5,c:6},[(a,b),(a,c)]))
        events = combine(lanes,'old',requests,'new')
        self.assertEqual([(x,y) for x,y,*_ in events],[(4,5),(2,3),(4,6)])
        self.assertEqual(combine({k:(3,0,v[2],[]) for k,v in lanes.items()},'old',requests,'new'),[])

    def test_abstentions_and_wrong_estimates(self):
        result = errors([dict(m=None,deg=None),dict(m=6.,deg=0.),dict(m=0.,deg=1.)])
        self.assertEqual(result['over_5m'],1)
        self.assertEqual(result['estimates'],2)
        self.assertAlmostEqual(result['m']['rmse'],np.sqrt(18))

    def test_weak_textures_need_a_spanning_edge(self):
        rows = {k:(None,None,n,0,span) for k,(n,span) in enumerate([(4,4),(7,3.9),(8,0)])}
        self.assertEqual(set(variants(rows)['adaptive']),{0,2})
