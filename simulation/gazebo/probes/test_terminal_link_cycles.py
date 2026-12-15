from itertools import combinations
import unittest

import numpy as np

from terminal_link_cycles import COPY, Replay, cycle, evaluator, records, separated


def fixture():
    robots = list('abcd')
    frames = []
    edges = []
    for i,(a,b) in enumerate(combinations(range(4),2)):
        indices = tuple(range(4*i,4*i+4))
        for j,r in zip(indices,(a,b,a,b)):
            pose = np.eye(4)
            pose[0,3] = 100*i+j
            frames.append(dict(id=str(j),robot_id=robots[r],T_local_camera=pose))
        edges.append(cycle.Edge(a,b,indices,np.eye(4)))
    return frames,robots,edges


class LinkTests(unittest.TestCase):
    def test_waits_for_both_checks_then_all_copies(self):
        frames,_,edges = fixture()
        arm = Replay(frames,'gray_split',8000,{}, {}, {},edges)
        arm.complete(('2','3'),0.)
        arm.radio.advance(1.)
        self.assertNotIn('certificate',arm.radio.by_kind)
        arm.complete(('0','1'),1.)
        self.assertEqual(COPY,248)
        self.assertEqual(arm.radio.by_kind['certificate'],3*COPY)
        done = arm.radio.free
        self.assertGreater(done,1.+3*COPY/1000.)
        arm.radio.advance(done-.001)
        self.assertFalse(arm.delivered)
        arm.radio.advance(done)
        self.assertEqual(arm.delivered,{0:done})

    def test_needs_all_six_delivered_links(self):
        frames,robots,edges = fixture()
        evaluate = evaluator(edges,separated(edges,records(frames,robots,edges)))
        delivered = {i:10.+i for i in range(1,6)}
        self.assertIsNone(evaluate(delivered)['first'])
        after = evaluate(delivered | {0:120.0001})
        self.assertEqual(after['first']['time_s'],120.0001)
        self.assertEqual(after['by_120']['retained'],[])
        self.assertEqual(after['final']['retained'],list(range(6)))
        self.assertEqual(evaluate(delivered | {0:120.})['by_120']['assignments'],1)

    def test_nearby_views_or_incompatible_transform_break_witness(self):
        frames,robots,edges = fixture()
        frames[4]['T_local_camera'] = frames[0]['T_local_camera']
        delivered = {i:10.+i for i in range(6)}
        self.assertIsNone(evaluator(edges,separated(edges,records(frames,robots,edges)))(delivered)['first'])
        frames,robots,edges = fixture()
        edges[0].T[0,3] = 10.
        self.assertIsNone(evaluator(edges,separated(edges,records(frames,robots,edges)))(delivered)['first'])


if __name__=='__main__':
    unittest.main()
