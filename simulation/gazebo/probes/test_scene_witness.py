"""Synthetic, independent-of-label checks for the E18 texture experiment."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import scene_witness as scene


XYZ = np.array([[0., 0, 0], [1., 3., 0], [3., 2., 1], [6., 1., 0]])
DESCRIPTORS = np.eye(4, 128, dtype=np.uint8)


def bank(points=XYZ, codes=DESCRIPTORS, ids=(1, 1, 2, 2)):
    return scene._Bank(points, codes, np.asarray(ids))


def witness(target, source):
    checker = scene.Witness.__new__(scene.Witness)
    checker.banks = dict(a=target, b=source)
    checker.owners = dict(a='one', b='two')
    return checker


class SceneWitnessTests(unittest.TestCase):
    def test_direction_and_unmodified_seed(self):
        seed = np.eye(4)
        seed[:2, :2] = [[0., -1], [1., 0]]
        seed[:2, 3] = [2., 1.]
        transformed = XYZ @ seed[:3, :3].T + seed[:3, 3]
        checker = witness(bank(transformed), bank())
        seed[0, 3] += .2
        before = seed.copy()
        forward = checker.assess_both('a', 'b', seed)
        reverse = checker.assess_both('b', 'a', np.linalg.inv(seed))
        for result in forward + reverse:
            self.assertTrue(result['ok'])
            self.assertAlmostEqual(result['shift_m'], .2)
            self.assertNotIn('T', result)
            json.dumps(result, allow_nan=False)
        np.testing.assert_array_equal(seed, before)
        with self.assertRaises(ValueError):
            checker.assess('a', 'a', seed)
        with self.assertRaises(ValueError):
            checker.assess('b', 'a', np.zeros((4, 4)))

    def test_exact_texture_rival_outside_pose_window(self):
        target = bank(np.vstack([XYZ, XYZ+[8., 2., 0]]),
                      np.vstack([DESCRIPTORS]*2), [1, 1, 2, 2, 3, 3, 4, 4])
        for a, b in ((target, bank()), (bank(), target)):
            basic, strict = witness(a, b).assess_both('a', 'b', np.eye(4))
            self.assertTrue(basic['ok'])
            self.assertFalse(strict['ok'])
            self.assertEqual(strict['reason'], 'ambiguous')

    def test_local_matches_are_not_sufficient(self):
        for other in (bank(ids=[1]*4), bank(XYZ + [.7, 0., 0.]),
                      bank(np.vstack([XYZ[:3], XYZ[2]+.01])),
                      bank(XYZ + [20., 0, 0])):
            decisions = witness(other, bank()).assess_both('a', 'b', np.eye(4))
            self.assertFalse(any(x['ok'] for x in decisions))
        decisions = witness(bank(XYZ/2), bank(XYZ/2)).assess_both('a', 'b', np.eye(4))
        self.assertFalse(any(x['ok'] for x in decisions))

    def test_texture_consensus_rejects_outlier(self):
        source = np.vstack((XYZ[:, :2], [1., 1.]))
        target = source.copy()
        target[-1] += .45
        np.testing.assert_array_equal(scene._consensus(source, target), [0, 1, 2, 3])

    def test_exclude_uprights_far_and_out_of_window(self):
        centres = [dict(key=str(t), t=t*10**9, body=np.eye(4),
                        objects=[dict(xy=np.zeros(2))]) for t in (90, 100, 110)]
        run = dict(centres=centres, stamps=np.array([60, 100, 100, 170])*10**9)
        points = np.array([[0., 0., 0], [3., 2., 0], [16., 0., 0], [5., 0., 0]])
        banks = dict(scene._banks(run, points, DESCRIPTORS, np.arange(4)))
        np.testing.assert_array_equal(banks['100'].xyz, [[3., 2., 0]])

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as work, patch.object(scene, 'ORDER', ('a',)), \
                patch.object(scene, '_Drive'), patch.object(scene, '_signature', return_value='v1'), \
                patch.object(scene, '_extract', return_value=(XYZ, DESCRIPTORS, np.arange(4))):
            job = Path(work)
            cache = job/'texture.npz'
            arrays = scene._load(job, cache)
            np.testing.assert_array_equal(scene._load(job, cache)['a_xyz'], XYZ)
            with patch.object(scene, '_signature', return_value='v2'):
                with self.assertRaisesRegex(ValueError, 'another archive'):
                    scene._load(job, cache)
            np.savez(cache, inputs='v1', digest='different', **arrays)
            with self.assertRaisesRegex(ValueError, 'Modified scene cache'):
                scene._load(job, cache)
