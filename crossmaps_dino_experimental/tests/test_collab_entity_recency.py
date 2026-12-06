import unittest

import numpy as np

from collab_entity_recency import direct_entity_contradiction, recent_entity_support


class RecentDisconfirmationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.box = rng.uniform(-.19, .19, (144, 3))
        self.plane = rng.uniform(-.33, .33, (144, 3))
        # A thin diagonal wall with 8 mm surface noise, not axis-aligned.
        self.plane[:, 2] = self.plane[:, 0] + rng.normal(0., .008, len(self.plane))

    def capture(self, fid, t, xyz, *, clock=0):
        return (fid, int((t+clock)*1e9), xyz, t)

    def views(self, points, t=100., prefix='A', clock=0):
        return [self.capture(prefix+'2', t, points+[.015,0.,0.], clock=clock),
                self.capture(prefix+'1', t-3., points, clock=clock)]

    def summary(self, rows, t=100., distinct=lambda a,b: a!=b, **kw):
        return recent_entity_support(rows, source_latest_ns=int(t*1e9), distinct=distinct, **kw)

    def test_old_overlap_cannot_overrule_two_independent_current_positions(self):
        historical = self.capture('old-right', 20., self.box)
        left = self.summary(self.views(self.box))
        right = self.summary(self.views(self.box+[1.9,0.,0.], prefix='B')+[historical])
        self.assertIsNotNone(left); self.assertIsNotNone(right)
        self.assertTrue(direct_entity_contradiction(left, right))
        self.assertTrue(direct_entity_contradiction(right, left))
        self.assertFalse(direct_entity_contradiction(left, self.summary(self.views(self.box+.02, prefix='B'))))
        # A small gap between two observed surfaces can be the opposite sides
        # of one object. Even zero measured overlap need not disconfirm it.
        self.assertFalse(direct_entity_contradiction(left, self.summary(self.views(self.box+[.5,0,0]))))

    def test_missing_tiny_old_and_same_view_are_not_a_veto(self):
        rows = self.views(self.box)
        tiny = np.repeat(self.box[:2], 70, axis=0)
        for invalid in [[], rows[:1], self.views(tiny), self.views(self.box, t=64.),
                        [rows[0],rows[0]], [rows[0],self.capture('copy',100.,self.box)],
                        [rows[0], ('f', 99_000_000_000, self.box, None)],
                        [rows[0],self.capture('weak',99.,tiny)]]:
            self.assertIsNone(self.summary(invalid))
            self.assertFalse(direct_entity_contradiction(self.summary(rows), self.summary(invalid)))
        self.assertIsNone(self.summary(rows, distinct=lambda l,r: False))

    def test_timing_compares_coordinator_receipts_not_cross_robot_ros_clock(self):
        left = self.summary(self.views(self.box, clock=143),t=243)
        right = self.summary(self.views(self.box+2, t=101, clock=188),t=289)
        self.assertTrue(direct_entity_contradiction(left,right))
        # Distinct passes with individually recent source observations; a
        # relocation between the two passes is not evidence of different IDs.
        later = self.summary(self.views(self.box+2,t=108), t=108)
        self.assertFalse(direct_entity_contradiction(left,later))

    def test_disjoint_patches_from_walls_and_floors_are_not_distinct_instances(self):
        for points in [self.plane, self.plane*np.array([1.,1.,0.])]:
            left = self.summary(self.views(points))
            right = self.summary(self.views(points+[3.,0.,3.]))
            self.assertIsNone(left); self.assertIsNone(right)
            self.assertFalse(direct_entity_contradiction(left,right))
        self.assertIsNone(self.summary(self.views(self.box),structural=True))
        self.assertIsNone(self.summary(self.views(self.box*5)))
        mixed = self.views(self.box)
        mixed.append(self.capture('other-corner',95.,self.box+[1.,0.,0.]))
        self.assertIsNone(self.summary(mixed))

    def test_bound_recent_frames_do_not_fish_in_historical_reservoir(self):
        rows = [self.capture(str(i),100-i,self.box[:1]) for i in range(5)] + self.views(self.box,t=94)
        self.assertIsNone(self.summary(rows))


if __name__=='__main__':
    unittest.main()
