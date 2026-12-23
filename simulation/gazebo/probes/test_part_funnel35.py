import unittest

import numpy as np

import part_funnel35 as probe


class FunnelTests(unittest.TestCase):
    def test_sparse_samples_are_not_full_segments_or_dominant_labels(self):
        labels = np.zeros((100, 120), dtype=int)
        labels[10, 10:18] = 4
        labels[10, 18:25] = 5
        xyz = np.array([[x, 10, 1.] for x in range(10, 25)])
        # Repeated points must not make label 4 dominant or give 5 eight pixels.
        points = np.vstack((xyz, xyz[:5].repeat(4, axis=0)))
        frame = dict(parts=[dict(id='x', owner=None, points=points)], K=np.eye(3),
                     depth=np.ones(labels.shape), rgb=np.zeros((*labels.shape, 3)))
        visible, stages, known = probe.support(frame, labels, None, None)
        self.assertEqual(visible['eight_pixels'], {4})
        self.assertFalse(visible['visible'])
        self.assertEqual(stages['sample'], {4, 5})
        self.assertEqual(stages['eight'], {4})
        self.assertIsNone(known['x'])
        frame['depth'][8] = .5
        _, stages, _ = probe.support(frame, labels, None, None)
        self.assertEqual(stages['sample'], {4, 5})
        self.assertFalse(stages['interior'])

    def test_object_once_per_placement_with_mutually_exclusive_losses(self):
        visible = {k: {1, 2, 3, 4} for k in probe.AREAS}
        xy = {k: {1, 2, 3, 4} for k in probe.LOCAL}
        left = visible, xy, dict(a=1, b=1, c=2, d=3, e=4)
        right = visible, dict(xy, eligible={1, 2, 3}, compact={1, 3}), dict(x=1, y=1, z=3)
        edges = {k: {('a', 'x'), ('b', 'y'), ('d', 'y')}
                 for k in probe.STAGES[probe.STAGES.index('center'):]}
        instances = {1: 'cup', 2: 'vase', 3: 'crate', 4: 'architecture/floor'}
        rows = list(probe.opportunities('drive', instances, left, right, edges))
        tables = probe.tables(rows + rows, ('object', 'architecture'))['visible']
        self.assertEqual(tables['object']['counts']['visible'], 6)
        self.assertEqual(tables['object']['counts']['assigned'], 2)
        self.assertEqual(tables['object']['distinct_by_recording']['assigned'], 1)
        self.assertEqual(tables['object']['first_loss'], {'compact': 2, 'center': 2})
        self.assertEqual(tables['architecture']['first_loss'], {'eligible.peer': 2})
        with self.assertRaisesRegex(ValueError, 'Non-nested'):
            probe.funnel(left, right, dict(edges, affinity=set()))

    def test_auxiliary_exclusion_counts_only_sides_without_a_native_patch(self):
        labels = {k: {1} for k in probe.AREAS}
        ordinary = {k: {1} for k in probe.LOCAL}
        left = labels, dict(ordinary, excluded={1: {'floor'}}), {'a': 1}
        right = labels, dict(ordinary, native=set(), eligible=set(), compact=set(),
                             excluded={1: {'mask'}}), {'b': 1}
        edges = dict.fromkeys(probe.STAGES[probe.STAGES.index('center'):], set())
        rows = list(probe.opportunities('drive', {1: 'cup'}, left, right, edges))
        report = probe.tables(rows, ('object',))['visible']['object']
        self.assertEqual(report['native_exclusions'], {'mask': 1})
        self.assertEqual(report['first_loss'], {'native.peer': 1})
        self.assertEqual(probe.physical_names(rows)['cup']['visible'], 1)


if __name__ == '__main__':
    unittest.main()
