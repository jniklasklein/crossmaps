from collections import Counter
import sys
from pathlib import Path
import unittest

import numpy as np

import terminal_sparse as run
from terminal_sparse_bank import separation


class ReplayTest(unittest.TestCase):
    def test_inventory(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            from terminal_capture import ROUTES
        finally:
            sys.path.pop(0)
        seen = Counter()
        for shape,kept,side,omit in run.cuts():
            seen[shape] += 1
            visits = [[x for j,x in enumerate(route) if (rover,j) not in omit]
                      for rover,route in ROUTES.items()]
            observed = tuple((a,b) for a,b in run.LINKS if set(visits[a]) & set(visits[b]))
            self.assertEqual(observed,kept)
            self.assertEqual(len(omit),6-len(kept))
            self.assertIn(1,visits[0])
            self.assertIn(13,visits[2])
        self.assertEqual(seen,dict(full=1,diamond=12,tail=24,ring=6,star=8,chain=24,negative=2))

    def test_reorder_and_veto_one_fit(self):
        a,b = (6,2),(6,3)
        records = [(a+b,None,['depth']), (b+a,None,['depth'])]
        self.assertEqual(run.filter_records(records,{a:1,b:0}),
                         dict(raw={1},depth=set(),scene={1},union=set()))
        self.assertEqual(run.filter_records(records,{a:0,b:1})['raw'],{0})
        self.assertEqual(run.filter_records(records,{b:1})['raw'],set())

    def test_grading_mixed_counts_against_clean_link(self):
        edges = [run.Edge(a,b,(),None) for a,b in [(0,1),(0,1),(0,2),(1,3)]]
        self.assertEqual(run.judge(range(4),edges,[2,1,2,0],[(0,1),(0,2),(2,3)]),
                         [2,1,1,1,1,1,1,2])
        with self.assertRaises(ValueError):
            run.judge([0],edges,[2],[])

    def test_other_visits_must_not_influence_cached_context(self):
        frames = [dict(index=i,robot_id='a',T_local_camera=np.eye(4)) for i in (0,4,16)]
        with self.assertRaises(ValueError):
            separation(frames)
        frames[-1]['T_local_camera'][0,3] = 7
        self.assertEqual(separation(frames),7.)

    def test_clusters_are_local_and_exact(self):
        frames = [dict(robot_id='a',T_local_camera=np.eye(4)) for i in range(3)]
        for i,f in enumerate(frames):
            f['T_local_camera'][0,3] = i*3.
        with self.assertRaises(ValueError):
            run.clusters(frames)
        frames[1]['robot_id'] = 'b'
        self.assertEqual(run.clusters(frames),[0,1,2])

    def test_pick_uses_first_trigger_then_witness_on_undirected_link(self):
        edges = [run.Edge(0,1,(4,2,6,2),None),run.Edge(0,1,(4,1,6,2),None),
                 run.Edge(1,0,(3,1,7,1),None)]
        order = {(3,1):1,(4,1):2,(4,2):3,(6,2):4,(7,1):5}
        self.assertEqual(run.earliest([2,0,1],edges,order),[1])


if __name__ == '__main__':
    unittest.main()
