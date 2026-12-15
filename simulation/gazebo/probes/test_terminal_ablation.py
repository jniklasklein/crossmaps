import unittest

from terminal_ablation import decide
from terminal_cycle import triangles,decide as cycle
from terminal_separation import compatibility
from test_terminal_clique import setup


class AblationTests(unittest.TestCase):
    def test_veto_removes_witness_support_on_other_links(self):
        edges,robots,frames = setup()
        apart = compatibility(edges,frames,robots)
        accepted = list(triangles(edges))
        raw = decide(edges,accepted,apart,set(range(6)))
        self.assertTrue(all(v==set(range(6)) for v in raw.values()))
        filtered = decide(edges,accepted,apart,set(range(1,6)))
        self.assertEqual(filtered['all'],{5})
        self.assertEqual(filtered['any'],set(range(1,6)))
        self.assertFalse(filtered['separated_joint'])
        reference,_ = cycle(edges[1:],4)
        for k in ('any','all','disjoint_any','disjoint_all'):
            self.assertEqual(filtered[k],{i+1 for i in reference[k]})

    def test_one_camera_reused(self):
        edges,robots,frames = setup()
        a = edges[0].frames[int(edges[0].source!=0)]
        j = int(edges[1].source!=0)
        edges[1].frames = edges[1].frames[:j]+(a,)+edges[1].frames[j+1:]
        apart = compatibility(edges,frames,robots)
        arms = decide(edges,triangles(edges),apart,set(range(6)))
        self.assertEqual(arms['all'],set(range(6)))
        self.assertNotEqual(arms['disjoint_all'],arms['all'])
        self.assertFalse(arms['separated_joint'])
