"""Only earlier, independent evidence can admit a planar observation."""
import unittest
import numpy as np
from landmark_prior30 import allowances


def support(time=4, dx=0., target='tc', reason='planar_only'):
    data = {k:dict(robot_id=k[0],T_local_camera=np.eye(4),arrival_s=clock)
            for k,clock in zip(('qa','ta','qb','tb','qc','tc'),(1,0,3,2,time,0))}
    second = np.eye(4)
    second[0,3] = dx
    strict = dict(rows=[('qa','ta',np.eye(4)),('qb','tb',second)],
                  proofs=[dict(earlier=0,now=1)],
                  fits=[dict(q='qc',t=target,T=np.eye(4),
                             context=dict(deferred=True,witness=dict(reason=reason)))])
    return list(allowances(data,strict))


class PriorTest(unittest.TestCase):
    def test_strictly_prior(self):
        self.assertEqual(len(support()),1)
        self.assertEqual(support(3),[])
        self.assertEqual(support(2),[])

    def test_fresh_target_and_both_predictions_required(self):
        self.assertEqual(support(target='tb'),[])
        self.assertEqual(support(dx=.076),[])
        self.assertEqual(len(support(dx=.074)),1)

    def test_only_planar_deferrals(self):
        self.assertEqual(support(reason='unilateral_pattern'),[])
        self.assertEqual(support(reason='chroma_conflict'),[])
