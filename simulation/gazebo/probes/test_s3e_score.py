import unittest

import numpy as np

from s3e_compare import consistent
from s3e_score import at, chords, nearby, separation, trajectories


class Scoring(unittest.TestCase):
    def test_local_fit_does_not_rescale_or_bridge_resets(self):
        rows = [dict(stamp_ns=t*100_000_000, epoch=int(t>=6), position=[0.,t,0.])
                for t in range(12)]
        gt = np.array([[t/10.,t+2.,7.] for t in np.arange(.5,11,1)])
        fits = trajectories(rows,gt)
        self.assertEqual([r['samples'] for r in fits],[5,5])
        for r in fits:
            self.assertAlmostEqual(r['rmse_m'],0)
        gt[:,1] *= 2
        self.assertGreater(trajectories(rows,gt)[0]['rmse_m'],1)
        self.assertEqual(trajectories(rows,gt[:4]),[])

    def test_interpolate_without_padding_or_bridging(self):
        gt = np.array([[0,1,1],[1,3,5],[4,2,2]])
        self.assertIsNone(at(gt,-1))
        self.assertIsNone(at(gt,2))
        np.testing.assert_array_equal(at(gt,.5),[2,3])
        np.testing.assert_array_equal(at(gt,4),[2,2])

    def test_chords_reject_resets_and_ignore_altitude(self):
        gt = np.array([[t,t,0] for t in range(11)])
        rows = [dict(stamp_ns=t*10**9,epoch=int(t>5),position=[0,1.1*t,t]) for t in range(11)]
        record = chords(rows,gt)
        self.assertEqual(record['excluded'],{'reset':1})
        self.assertAlmostEqual(record['signed_error_m']['median'],.5)

    def test_earlier_only(self):
        points = {k:np.array([x,0.]) for k,x in zip('abc',[0.,9.,8.])}
        meta = {k:dict(stamp_ns=i,robot_id=r) for i,(k,r) in enumerate(zip('abc','xyx'))}
        rows = [dict(pair=['b','a'],ok=False)]
        record = nearby(meta,rows,points)
        self.assertEqual(record['bins']['5'],dict(available=1,retrieved=0))
        self.assertEqual(record['bins']['10'],dict(available=2,retrieved=1))
        self.assertEqual(separation(rows,points)['bins_m_0_5_10_20_inf'],[0,1,0,0])

    def test_compare_disallows_unpaired_observations(self):
        with self.assertRaises(ValueError):
            consistent(dict(local_pairs=[dict(pair=['a','b'])]),dict(local_pairs=[]))


if __name__ == '__main__':
    unittest.main()
