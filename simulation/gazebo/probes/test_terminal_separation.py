import unittest

from terminal_separation import decide
from test_terminal_clique import setup


class SeparationTests(unittest.TestCase):
    def test_control_ignores_cycle_geometry(self):
        edges,robots,frames = setup()
        edges[0].T[0,3] += 10
        arms,d = decide(edges,frames,robots)
        self.assertEqual(arms['spatial_only'],set(range(6)))
        for i,w in d['spatial_witnesses'].items():
            self.assertEqual(w[0],i)
            self.assertEqual(set(w),set(range(6)))
        self.assertEqual(arms['separated_any'],set(range(1,6)))
        self.assertEqual(arms['separated_all'],{5})
        self.assertFalse(arms['separated_joint'])

    def test_three_rover_equivalence(self):
        edges,robots,frames = setup()
        edges = [e for e in edges if max(e.link)<3]
        arms,d = decide(edges,frames,robots[:3])
        self.assertTrue(all(v=={0,1,2} for v in arms.values()))
        self.assertEqual(d['joint_assignments'],1)

    def test_missing_link_and_overlapping_camera(self):
        edges,robots,frames = setup()
        for subset in (edges[:-1],edges):
            if subset==edges:
                frames[0]['T_local_camera'] = frames[4]['T_local_camera']
            arms,_ = decide(subset,frames,robots)
            self.assertFalse(arms['spatial_only'])
            self.assertFalse(arms['separated_joint'])
            self.assertTrue(arms['separated_any'])
