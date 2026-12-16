"""Checks on E18's blind rescue and decision counting, without Kimera data."""
import unittest
from types import SimpleNamespace
import numpy as np

from full_rescue import separated
from full_rescue_score import agreements, masks, verdict


class Recovery(unittest.TestCase):
    def test_view_votes_need_independent_baselines(self):
        xy = np.array([[0,0],[6,0],[5,0]])
        self.assertTrue(separated(xy,xy,[(0,0),(1,1)]))
        for pair in ((0,1),(1,0),(1,2),(2,1)):
            self.assertFalse(separated(xy,xy,[(0,0),pair]))

    def test_unknown_is_not_positive_and_conflict_wins(self):
        no = np.zeros(3,dtype=bool)
        yes = ~no
        veto = np.array([False,True,False])
        part = np.array([True,True,False])
        arms = masks(veto,no,part,no,yes,no)
        self.assertFalse(arms['two_cues'].any())
        self.assertEqual(arms['close_or_parts'].tolist(),[True,False,False])
        self.assertFalse(arms['close'].any())
        self.assertTrue(arms['distinctive_no_veto'].all())
        self.assertEqual(arms['distinctive'].tolist(),[True,False,True])
        self.assertEqual(verdict([None, True]),'unknown')
        self.assertEqual(verdict([None, False]),'wrong')
        self.assertEqual(verdict([True, True]),'correct')

    def test_strict_context_needs_both_modalities(self):
        x = np.eye(4,dtype=bool)
        views, parts, conflict, texture_only = x
        strict = views | parts | conflict | texture_only
        arms = masks(conflict,views | conflict,parts,strict,strict,strict)
        np.testing.assert_array_equal(arms['close_dino'],views | parts)
        np.testing.assert_array_equal(arms['close_dino_no_veto'],views | parts | conflict)
        arms = masks(conflict,views,parts,strict,strict,~parts)
        np.testing.assert_array_equal(arms['close_dino'],views)

    def test_all_includes_later_agreements_but_not_identical_views(self):
        def translation(x):
            p = np.eye(4)
            p[0,3] = x
            return p
        bank = {k:dict(T_local_camera=translation(x)) for k,x in zip('abcdef',[0,0,1,1,2,2])}
        trial = SimpleNamespace(_distinct_views=lambda a,b: not np.array_equal(
            a['T_local_camera'],b['T_local_camera']))
        checks = [('a','b'), ('b','a'), ('c','b'), ('e','f'), ('a','d')]
        fits = {k:translation(0.) for k in checks}
        fits['c','b'] = translation(1.)
        accepted = list(agreements(checks,fits,bank,trial))
        self.assertEqual(accepted, [(checks[i],checks[j]) for j in (2,3) for i in range(j)])


if __name__ == '__main__':
    unittest.main()
