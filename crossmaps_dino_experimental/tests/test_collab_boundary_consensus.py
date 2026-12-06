import unittest

import numpy as np

from collab_boundary_consensus import BoundaryConsensus


class BoundaryConsensusTest(unittest.TestCase):
    surface = np.array([[.013, .014, 1.012], [.213, .014, 1.012]])

    def put(self, m, fid, x, labels, rover='B', points=None):
        m.observe(fid, rover, [x, 0, 0], self.surface if points is None else points,
                  np.asarray(labels, np.int32), [0, 0, 1])

    def query(self, m, labels=(1, 1), fid='current', rover='A', points=None):
        return m.refine(fid, rover, [0, 0, 0], self.surface if points is None else points,
                        np.asarray(labels, np.int32), [0, 0, 1])

    def test_add_and_retract_conflict_without_overwriting_capture(self):
        m = BoundaryConsensus()
        self.put(m, 'left', .25, [1, 2])
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        self.put(m, 'right', -.25, [1, 2])
        original = np.array([1, 1], dtype=np.int32)
        corrected, why = self.query(m, original)
        np.testing.assert_array_equal(corrected, [1, 0])
        np.testing.assert_array_equal(why, ['kept', 'conflict'])
        np.testing.assert_array_equal(original, [1, 1])
        # Graph split: shared 2 is now local-only on the peer; old votes disappear.
        self.put(m, 'left', .25, [1, -3])
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        self.assertTrue(m.forget('right'))
        self.assertFalse(m.forget('not-a-frame'))

    def test_local_owner_only_votes_on_its_own_rover_and_must_be_consistent(self):
        m = BoundaryConsensus()
        for fid, x in [('a', 0.), ('b', .25)]:
            self.put(m, fid, x, [-10, 0], rover='B')
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        np.testing.assert_array_equal(self.query(m, rover='B')[0], [0, 1])
        self.put(m, 'b', .25, [-11, 0], rover='B')
        np.testing.assert_array_equal(self.query(m, rover='B')[0], [1, 1])

    def test_capture_cannot_vote_on_itself_or_create_positive_owners(self):
        m = BoundaryConsensus()
        self.put(m, 'query', 0., [2, 2])
        self.put(m, 'different', .3, [2, 2])
        np.testing.assert_array_equal(self.query(m, fid='query')[0], [1, 1])
        np.testing.assert_array_equal(self.query(m, (0, -4))[0], [0, -4])

    def test_parked_robots_are_one_view_even_with_many_captures(self):
        m = BoundaryConsensus()
        for i, x in enumerate([0., .002, .007, -.001, .035, -.002]):
            self.put(m, str(i), x, [2, 2], ['A', 'B'][i % 2])
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        self.put(m, 'moved', .3, [2, 2])
        np.testing.assert_array_equal(self.query(m)[0], [0, 0])

    def test_occlusion_gap_mixed_cell_and_unmeasured_space_do_not_vote(self):
        m = BoundaryConsensus(voxel_m=.08)
        # First surface: same cell but 3 cm behind the query. Second: no clear
        # owner at the edge; many unlabeled samples are not an alternate owner.
        points = np.array([[.013,.014,1.042],[.213,.014,1.012],[.215,.014,1.012]])
        for fid, x in [('l', 0.), ('r', .25)]:
            self.put(m, fid, x, [2, 2, 0], points=points)
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        # A pixel with no valid hit at all must also keep its observed label.
        for fid, x in [('l', 0.), ('r', .25)]:
            self.put(m, fid, x, [2, 2])
        invalid = np.array([[np.nan,0.,0.],[.213,.014,-1.]])
        np.testing.assert_array_equal(self.query(m, points=invalid)[0], [1, 1])

    def test_viewpoint_chain_and_replacement_order_do_not_change_independence(self):
        m = BoundaryConsensus()
        for i, x in enumerate((.1, 0., .2)):
            self.put(m, str(i), x, [1, 2])
        np.testing.assert_array_equal(self.query(m)[0], [1, 0])
        for fid, x in [('1', 0.), ('0', .1)]:
            self.put(m, fid, x, [1, 2])
        np.testing.assert_array_equal(self.query(m)[0], [1, 0])

    def test_inspection_counts_ignored_local_and_repeated_views_separately(self):
        m = BoundaryConsensus()
        self.put(m, 'one', .30, [-1, 1])
        self.put(m, 'two', .35, [-1, 1])
        self.put(m, 'three', .60, [-2, -9], rover='A')
        self.put(m, 'four', .80, [2, -9], rover='A')
        counts = m.inspect('heldout', 'A', [0,0,0], self.surface, np.array([1, 1]))
        self.assertEqual(counts['raw_support'].tolist(), [0, 2])
        self.assertEqual(counts['raw_ignored_peer_local'].tolist(), [2, 0])
        self.assertEqual(counts['raw_own_shared_opposition'].tolist(), [1, 0])
        self.assertEqual(counts['raw_own_local_opposition'].tolist(), [1, 2])
        self.assertEqual(counts['independent_support'].tolist(), [0, 1])
        self.assertEqual(counts['independent_total'].tolist(), [2, 3])
        self.assertEqual(counts['independent_best_opposition'].tolist(), [1, 2])

    def test_dense_tiled_query_has_no_seams(self):
        m = BoundaryConsensus()
        for fid, x in [('a', .3), ('b', .65)]:
            self.put(m, fid, x, [1, 2])
        points = np.tile(self.surface, (9000, 1))
        labels = np.ones(len(points), dtype=np.int32)
        result, reasons = self.query(m, labels, points=points)
        np.testing.assert_array_equal(result, np.tile((1, 0), 9000))
        np.testing.assert_array_equal(reasons == 'conflict', result == 0)

    def test_ambiguous_independent_votes_and_finite_capacity(self):
        m = BoundaryConsensus(max_captures=3, max_cells_per_capture=1)
        for i, owner in enumerate((1, 2, 2)):
            self.put(m, str(i), i*.25, [owner, owner])
        # 2 to 1 with a .70 threshold is explicitly unresolved.
        np.testing.assert_array_equal(self.query(m)[0], [1, 1])
        self.put(m, '3', .75, [2, 2])
        np.testing.assert_array_equal(self.query(m)[0], [0, 1])
        self.assertEqual(m.stats(), dict(captures=3, cells=3, evicted_captures=1,
                                         thinned_captures=4))


if __name__ == '__main__':
    unittest.main()
