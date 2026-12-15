"""Protocol controls for the two-traversal Kimera diagnosis."""
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np

from duo_roman import mutual, shortlist
from duo_roman_score import coverage, evaluate


class RomanDiagnostic(unittest.TestCase):
    def test_metric_matches_require_distinctive_reverse_and_forward(self):
        zero = np.zeros(32,dtype=np.uint8)
        one = np.ones(32,dtype=np.uint8)
        a = np.stack([zero,one])
        self.assertEqual(mutual(a,a),2)
        b = np.stack([zero,zero,one])
        self.assertEqual(mutual(a,b),1)
        self.assertEqual(mutual(b,a),1)
        self.assertEqual(mutual(a,b[:1]),0)

    def test_metric_pool_cannot_see_own_or_future_captures(self):
        frames = [dict(robot_id=k) for k in 'aaaba']
        vec = np.ones((1,32),dtype=np.uint8)
        with ThreadPoolExecutor(1) as pool:
            rows = list(shortlist(frames,[vec]*len(frames),pool))
        self.assertEqual(rows,[((3,0),0),((3,1),0),((4,3),0)])

    def test_missing_reference_is_not_a_failure_or_visible(self):
        frames = [dict(id=r, robot_id=r, epoch=0, T_local_camera=np.eye(4)) for r in 'ab']
        stats,truth,visible = coverage(frames,{'a':np.eye(4),'b':None},{})
        self.assertEqual((stats['possible'],stats['with_reference'],stats['overlap']),(1,0,0))
        result = evaluate({('b','a'):dict(ok=True,T_target_source=np.eye(4))},truth,visible)
        self.assertEqual((result['unscored'],result['correct'],result['wrong']),(1,0,0))

    def test_fit_does_not_require_or_imply_visibility(self):
        pair = ('b','a')
        truth = {pair:np.eye(4)}
        fit = {pair:dict(ok=True,T_target_source=np.eye(4))}
        self.assertEqual(evaluate(fit,truth,{})['correct'],1)
        miss = evaluate({pair:dict(ok=False)},truth,{pair:.45})
        self.assertEqual((miss['retrieved_overlap'],miss['verified']),(1,0))


if __name__ == '__main__':
    unittest.main()
