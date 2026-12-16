"""Use --compare-roman with the scoring arguments for actual six-route parity."""
import itertools
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from full_data import file_hash
from graph_place21 import combine, main, positive_hits, vote_matrix
from paired_metrics import grade, place_auc
from paired_prepare import ORDER


def fixture():
    # One labelled centre per drive; c is not within 10 m of any peer.
    poses = {}
    for k, x in zip('abc', [0., 1., 70.]):
        T = np.eye(4)
        T[0, 3] = x
        poses[k] = T
    pairs = list(itertools.combinations(poses, 2)) + [('a', '?')]
    return SimpleNamespace(
        pairs=pairs, rows={pair: i for i, pair in enumerate(pairs)},
        known=poses, index={k: i for i, k in enumerate(poses)},
        judge=lambda a, b, T: grade(np.linalg.inv(poses[a]) @ poses[b], T),
        dist=np.array([[np.nan, 1, 70], [1, np.nan, 69], [70, 69, np.nan]]))


class PlaceTests(unittest.TestCase):
    def test_select_whole_estimate_in_original_priority(self):
        merged = combine({1: ('near', 4)}, {1: ('street', 9), 2: ('street', 5)},
                         {1: ('graph', 7), 2: ('graph', 9), 3: ('graph', 6)})
        self.assertEqual(merged, {1: ('near', 4), 2: ('street', 5), 3: ('graph', 6)})

    def test_symmetric_counts_and_unknown_labels(self):
        ev = fixture()
        matrix = vote_matrix(ev, {1: (np.eye(4), 5), 3: (np.eye(4), 9)})
        np.testing.assert_array_equal(matrix, [[0, 0, 5], [0, 0, 0], [5, 0, 0]])
        for n in (-1, 0, 5.1, np.nan):
            with self.assertRaises(ValueError):
                vote_matrix(ev, {0: (np.eye(4), n)})

    def test_gallery_filter_and_reverse_pose(self):
        ev = fixture()
        estimates = {0: (ev.known['b'], 6), 1: (np.eye(4), 30)}
        counts = vote_matrix(ev, estimates)
        self.assertEqual(positive_hits(ev, counts, estimates),
                         dict(positive=2, places=2, poses=2, above_sweep=0))
        self.assertEqual(positive_hits(ev, counts, estimates, True),
                         dict(positive=2, places=1, poses=1, above_sweep=1))

    def test_place_does_not_require_correct_pose(self):
        ev = fixture()
        estimates = {0: (ev.known['c'], 6)}
        counts = vote_matrix(ev, estimates)
        self.assertEqual(positive_hits(ev, counts, estimates),
                         dict(positive=2, places=2, poses=0, above_sweep=0))
        self.assertEqual(place_auc(ev.dist, counts)['auc'], 1.)
        zero = vote_matrix(ev, {})
        self.assertEqual(positive_hits(ev, zero, {})['positive'], 0)
        self.assertEqual(place_auc(ev.dist, zero)['zero_top'], 2)


def compare_roman(ev, counts, p):
    # Use the pinned evaluator itself. Only non-PR imports (plotting, camera,
    # map I/O and static types) are stubbed; no PR code or NumPy is patched.
    pyplot = SimpleNamespace(Axes=object, Figure=object)
    with patch.dict(sys.modules, {
        'matplotlib': SimpleNamespace(pyplot=pyplot), 'matplotlib.pyplot': pyplot,
        'robotdatapy': SimpleNamespace(), 'robotdatapy.camera': SimpleNamespace(CameraParams=object),
        'shapely': SimpleNamespace(geometry=SimpleNamespace(Polygon=object)),
        'roman.align.results': SimpleNamespace(SubmapAlignResults=object),
        'roman.map.map': SimpleNamespace(ROMANMap=object),
        'roman.utils': SimpleNamespace(expandvars_recursive=None),
    }):
        from roman.align import evaluate
        if file_hash(Path(evaluate.__file__)) != '72634119f744c8e1e79a94beb6791e469db6741a9c134779678af4f9d36447a3':
            raise ValueError('Expected mit-acl/roman evaluator at a05975e')
        official = evaluate.SubmapAlignEvaluator(evaluate.EvalParams(robot_names=list(ORDER)))
        official.results['cm'] = None
        pairs = official.separate_pairs_results['cm'] = {}
        blocks = {name: [ev.index[k] for k in keys if k in ev.index]
                  for name, keys in zip(ORDER, ev.keys)}
        for a, b in itertools.combinations(ORDER, 2):
            select = np.ix_(blocks[a], blocks[b])
            pairs[a, b] = SimpleNamespace(robots_nearby_mat=ev.dist[select],
                                          clipper_num_associations=counts[select])
        curve = official.evaluate_place_recognition_sweep()['cm']
        precision = [np.nan if r['precision'] is None else r['precision'] for r in p['sweep']]
        np.testing.assert_allclose(curve.precisions, precision, rtol=0, atol=1e-14)
        np.testing.assert_allclose(curve.recalls, [r['recall'] for r in p['sweep']], rtol=0, atol=1e-14)
        positive = evaluate.PRSweep(curve.precisions[1:], curve.recalls[1:])
        np.testing.assert_allclose(curve.get_auc(), p['auc'], rtol=0, atol=1e-14)
        np.testing.assert_allclose(positive.get_auc(), p['positive_only_auc'], rtol=0, atol=1e-14)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--compare-roman']:
        del sys.argv[1]
        main(upstream=compare_roman)
        print('Matched ROMAN evaluator: all place thresholds, full and positive-only AUC.')
    else:
        unittest.main()
