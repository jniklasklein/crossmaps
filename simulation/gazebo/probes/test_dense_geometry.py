"""Synthetic registration, ambiguity and wire-budget controls for E14."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import dense_fit as fit
import dense_indoor as indoor
import dense_street as street
from test_mv_objects import pair, shift


def corner():
    rng = np.random.default_rng(42)
    # Three mutually perpendicular patches constrain all six pose axes.
    return np.vstack([np.insert(rng.uniform(-1.5, 1.5, (1800, 2)), i, 2, axis=1)
                      for i in range(3)])


class TestDenseFit(unittest.TestCase):
    def test_source_to_target_from_nonidentity_seed(self):
        points = corner()
        T = fit.increment([.01, -.015, .02, .025, .02, -.025])
        seed = shift(.01)
        for levels in (fit.INDOOR, fit.STREET):
            result = fit.refine(points, fit.transform(points, T), seed, levels)
            self.assertTrue(result['ok'])
            self.assertGreater(result['after'], result['before'])
            np.testing.assert_allclose(result['T'], T, atol=.001)
            np.testing.assert_array_equal(seed, shift(.01))

    def test_good_overlap_does_not_override_rotation_bound(self):
        x = corner()
        target = fit.transform(x, fit.increment([.10, 0, 0, .03, .02, .01]))
        result = fit.refine(x, target, np.eye(4))
        self.assertGreater(result['after'], .95)
        self.assertGreater(result['angle'], 5)
        self.assertFalse(result['ok'])

    def test_single_update_clips_displacement(self):
        x = corner()
        tree = cKDTree(fit.transform(x, shift(.2)))
        n, valid = fit.normals(tree)
        step, _ = fit.update(x, tree, n, valid, np.eye(4), .4)
        self.assertAlmostEqual(np.linalg.norm(step[3:]), .1)
        self.assertLessEqual(np.linalg.norm(step[:3]), .04)

    def test_one_wall_or_too_few_points_retains_seed(self):
        for x, reason in ((corner()[:1800], 'underconstrained'), (corner()[:20], 'sparse')):
            result = fit.refine(x, x, shift(.02), fit.INDOOR)
            self.assertFalse(result['ok'])
            self.assertEqual(result['reason'], reason)
            np.testing.assert_array_equal(result['T'], shift(.02))

    def test_holes_and_depth_boundaries_do_not_create_points(self):
        d = np.full((7, 7), 2.)
        d[3, 3] = 0.
        p = fit.points(dict(depth=d, K=np.eye(3)), stride=1)
        self.assertEqual(len(p), 20)
        self.assertTrue(np.all(p[:, 2] == 2.))
        with self.assertRaises(ValueError):
            fit.refine(np.array([[np.nan, 0., 0.]]), p, np.eye(4))


class TestIndoorRefinement(unittest.TestCase):
    def test_colour_veto_requires_local_and_multiview_disagreement(self):
        unrelated = [dict(conflicts=1), dict(conflicts=1)]
        local = [dict(conflicts=0), dict(conflicts=2)]
        self.assertFalse(indoor.challenge(unrelated, .5)['combined'])
        self.assertFalse(indoor.challenge(local, .85)['combined'])
        self.assertTrue(indoor.challenge(local, .849)['combined'])

    def test_global_colour_shift_vs_local_change(self):
        common = np.array([.6, .1, .2])
        for n, expected in ((11, 0), (12, 2)):
            tiles = [(i, common + (float(i<2), 0., 0.)) for i in range(n)]
            with patch.object(indoor, 'tile_offsets', return_value=tiles):
                rows = indoor.contradict({}, {}, np.eye(4))
            self.assertEqual([r['conflicts'] for r in rows], [expected, expected])

    def test_no_proposal_never_rereads_views(self):
        self.assertIsNone(indoor.revisit(None, dict(picks={'tracked': None})))

    def test_revisit_uses_decoded_views_and_requires_exact_budget(self):
        a, b = pair('a'), pair('b')
        a.frames[0]['depth'][10, 10] = 1.12338
        budget = len(indoor.encode(a)) + 4 + indoor.REPLY
        selected = dict(ids=[['a-0','a-1'],['b-0','b-1']], T=shift(.01), photo=.6)
        row = dict(picks={'tracked':0}, records=[selected], cap=budget, bytes=budget)
        with patch.object(indoor, 'cloud') as cloud, patch.object(indoor, 'contradict', return_value=[]), \
             patch.object(indoor, 'refine', return_value=dict(ok=False, T=shift(1.))):
            answer = indoor.revisit(([a], [b]), row)
            source = cloud.call_args_list[0].args[0]
            self.assertIsNot(source, a)
            self.assertAlmostEqual(source.frames[0]['depth'][10,10], 1.123, places=5)
            self.assertIs(cloud.call_args_list[1].args[0], b)
            np.testing.assert_array_equal(answer['T'], selected['T'])
            with self.assertRaises(ValueError):
                indoor.revisit(([a], [b]), dict(row, cap=budget-1))
            self.assertEqual(cloud.call_count, 2)


class TestStreetRefinement(unittest.TestCase):
    def test_surface_packet_quantization_and_range(self):
        points = np.array([[.0014, 3.14159, -1.0327], [32., -32., 0.]])
        data = street.encode({'b':points, 'a':points[:1]})
        self.assertEqual(street.encode({'a':points[:1], 'b':points}), data)
        decoded = street.decode(data)
        np.testing.assert_allclose(decoded['b'], points, atol=.0005)
        for v in (32.1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                street.encode({'a':np.full((1, 3), v)})

    def test_refine_only_when_surface_and_reply_fit(self):
        frames = [dict(robot_id=k) for k in ('a','b')]
        a, b = dict(i=np.array([[.1234, 1., 2.]])), dict(j=np.zeros((1,3)))
        ids = [['i','j']]
        seed = dict(primary=dict(accepted=True), estimates=[dict(ids=ids[0],local=shift(.01))], bytes=6)
        total = 6+len(street.encode(a))+4+256
        with patch.object(street.graph,'summarize'), patch.object(street.graph,'packet',return_value=b'abc'), \
             patch.object(street.graph,'evaluate',return_value=seed), \
             patch.object(street,'surfaces',side_effect=[a,b,a,b]), \
             patch.object(street,'refine',return_value=dict(ok=False,reason='sparse',T=shift(1.))) as refine:
            short = street.run_blind(frames,ids,total-1)
            refine.assert_not_called()
            self.assertEqual(short['required'],total)
            self.assertEqual(short['bytes'],6)
            result = street.run_blind(frames,ids,total)
            self.assertEqual(result['bytes'],total)
            self.assertAlmostEqual(refine.call_args.args[0][0,0],.123)
            np.testing.assert_array_equal(result['rows'][0]['dense'],shift(.01))

    def test_scoring_requires_both_bounds_and_a_reference(self):
        labels = dict(a=shift(1.2), b=shift(1.), missing=None)
        Ms = [fit.increment([0,0,np.radians(deg), .2+dx,0,0])
              for dx,deg in [(.099,4.99),(.101,0.),(0.,5.01)]]
        unknown = dict(ids=['a','missing'], dense=shift(.2))
        rows = [dict(ids=['a','b'], dense=T) for T in Ms]+[unknown]
        score = street.report(rows,labels,'dense')
        self.assertEqual((score['n'],score['passed']), (3,1))
        self.assertEqual(street.report([unknown],labels,'dense'),dict(n=0))
