import unittest

from terminal_motion_replay import exclusive, outcome, screens
from terminal_cycle import Edge


class TestScreen(unittest.TestCase):
    def test_rival_on_same_peer_blocks_both_not_third_peer(self):
        edges = [Edge(0,1,(0,1,2,3),None),Edge(1,0,(4,2,5,0),None),
                 Edge(0,2,(0,6,2,7),None)]
        places = [0,1,0,1,4,4,6,6]
        self.assertEqual(exclusive([0,2],edges,places),{0,2})
        self.assertEqual(exclusive([0,1,2],edges,places),{2})
        # Both directions can be corroborating observations, not rivals.
        places[4:6] = [1,1]
        self.assertEqual(exclusive([0,1,2],edges,places),{0,1,2})

    def test_cross_visit_certificate_cannot_claim_one_location(self):
        edges = [Edge(0,1,(0,1,2,3),None)]
        self.assertFalse(exclusive([0],edges,[0,1,2,1]))

    def test_conflict_and_rival_ablation_do_not_reinstate_a_vetoed_fit(self):
        edges = [Edge(0,1,(0,1,2,3),None),Edge(1,0,(4,2,5,0),None),
                 Edge(1,0,(1,0,3,2),None)]
        places = [0,1,0,1,4,4]
        x = screens(dict(raw={0,1},union={0}),edges,places)
        self.assertEqual(x,dict(exclusive={0},rival=set(),coherent={0},both=set()))
        y = screens(dict(raw={0,2},union={0}),edges,places)
        self.assertEqual(y,dict(exclusive={0},rival={0},coherent=set(),both=set()))
        z = screens(dict(raw={0},union={0}),edges,places)
        self.assertEqual(z['both'],{0})

    def test_paired_score_includes_mixed_and_rejects_duplicate(self):
        edges = [Edge(a,b,(),None) for a,b in [(1,0),(2,0),(3,2),(0,1)]]
        self.assertEqual(outcome(edges,[0,1,2],[2,1,0]),(1,34))
        with self.assertRaises(ValueError):
            outcome(edges,[0,3],[2,1,0,0])


if __name__ == '__main__':
    unittest.main()
