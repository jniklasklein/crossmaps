"""E17 checks for exact E14 cloud construction, frame convention and fallback."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import dense_fit
import dense_street
from full_data import file_hash
from full_dense import Refiner, _Drive, _surface


def refiner(target, source):
    obj = Refiner.__new__(Refiner)
    obj.lookup = {'a': ('first', 0), 'b': ('second', 0)}
    obj._get = {'a': target, 'b': source}.__getitem__
    return obj


class FullDenseTests(unittest.TestCase):
    def test_streaming_matches_original_street_surfaces_across_chunks(self):
        rng = np.random.default_rng(42)
        K = np.array([[60., 0, 32], [0, 60., 24], [0, 0, 1]])
        frames = [dict(id=str(i), K=K, depth=rng.uniform(1.98, 2.02, (48, 64)),
                       T_local_camera=dense_fit.increment([0, .1, 0, .01*i, 0, 0]))
                  for i in range(70)]
        expected = dense_street.surfaces(frames, ['20'])['20']
        actual = _surface(iter(frames), frames[20]['T_local_camera'])
        self.assertGreater(len(actual), 100)
        np.testing.assert_array_equal(actual, expected)

    def test_window_excludes_far_views_and_late_revisits(self):
        drive = _Drive.__new__(_Drive)
        drive.stamps = np.arange(201) * 10**9
        drive.poses = np.repeat(np.eye(4)[None], len(drive.stamps), axis=0)
        drive.poses[89, 0, 3] = 4.5
        drive.poses[91, 2, 3] = 4.51
        drive.centres = [dict(index=i, t=drive.stamps[i]) for i in (90, 100, 110)]
        self.assertEqual(list(drive.window(1)), [i for i in range(40, 161) if i != 91])

    def test_leading_motion_trim_and_empty_intermediate_block(self):
        with tempfile.TemporaryDirectory() as work:
            d = _Drive.__new__(_Drive)
            d.folder, d.name = Path(work), 'drive'
            d.leading = 1
            d.blocks = []
            d.edges = np.array([0, 3, 3, 6])
            d.stamps = np.array([12, 13, 14, 15])
            d.poses = np.repeat(np.eye(4)[None], 4, axis=0)
            for i, stamps in enumerate(([11, 12, 13], [], [14, 15, 16])):
                file = d.folder / f'{i}.npz'
                np.savez(file, stamps=stamps, owner=d.name)
                d.blocks.append(dict(file=file.name, sha256=file_hash(file)))

            def images(store, data, i):
                return None, int(data['stamps'][i]), np.eye(3)

            with patch('full_dense.images', side_effect=images):
                samples = list(d.frames(np.array([0, 2, 3]), None))
                self.assertEqual([f['depth'] for f in samples], [12, 14, 15])
                d.blocks[2]['sha256'] = 'mismatched'
                with self.assertRaises(ValueError):
                    list(d.frames(np.array([2]), None))

    def test_level_seed_to_optical_fit_and_back(self):
        rng = np.random.default_rng(9)
        points = np.vstack([np.insert(rng.uniform(-1.5, 1.5, (1800, 2)), i, 2, axis=1)
                            for i in range(3)])
        a = dense_fit.increment([.02, .1, -.01, -.2, .07, .05])
        b = dense_fit.increment([-.1, .05, -.03, 0., .03, -.02])
        seed = dense_fit.increment([0., 0., .2, .4, -.6, 0.])
        actual = dense_fit.increment([.01, -.015, .02, .025, .02, -.025]) @ seed
        target = dense_fit.transform(points, np.linalg.inv(a) @ actual @ b)
        obj = refiner((target, a, 9), (points, b, 13))
        pose, info = obj.refine('a', 'b', seed)
        self.assertTrue(info['ok'])
        self.assertEqual(info['source_frames'], 13)
        self.assertEqual(info['target_frames'], 9)
        self.assertEqual(info['bytes'], 132 + len(dense_street.encode({'b': points})))
        np.testing.assert_allclose(pose, actual, atol=.001)
        json.dumps(info, allow_nan=False)

    def test_failure_does_not_replace_layout_seed(self):
        view = (np.zeros((20, 3)), np.eye(4), 1)
        seed = np.eye(4)
        obj = refiner(view, view)
        with patch.object(dense_fit, 'refine', return_value=dict(
                T=np.ones((4, 4)), ok=False, reason='unsupported')):
            result, info = obj.refine('a', 'b', seed)
        self.assertIsNone(result)
        self.assertEqual(info['reason'], 'unsupported')
        self.assertNotIn('T', info)
        np.testing.assert_array_equal(seed, np.eye(4))
        with self.assertRaises(ValueError):
            obj.refine('a', 'a', seed)
        with self.assertRaises(ValueError):
            obj.refine('a', 'b', np.zeros((4, 4)))
