"""Synthetic, label-free checks for the DINO scene witness."""
import json
import unittest

import numpy as np

from scene_semantic import Semantic, _distinct, _match, _submaps


def part(key, xyz, owner=None):
    p = np.asarray(xyz) + np.array([[.1, 0, 0], [0, 0, 0], [-.1, 0, 0]])
    return dict(local_id=key, entity_id=owner, quality=.8, dino=np.array([0., 2.]),
                points_camera=p)


class SceneSemanticTest(unittest.TestCase):
    def setUp(self):
        self.T = np.array([[0., -1, 0, 2], [1., 0, 0, 1],
                           [0., 0, 1, .2], [0., 0, 0, 1]])
        self.source = np.array([[1., 1, 0], [5., 1, 0], [5., 5, 0]])
        self.target = self.source @ self.T[:3, :3].T + self.T[:3, 3]
        self.dino = np.eye(3)

    def test_order_and_transform_direction(self):
        w = Semantic.__new__(Semantic)
        w.maps = dict(src=(self.source, self.dino), dst=(self.target[::-1], self.dino[::-1]))
        result = w.assess('dst', 'src', self.T)
        self.assertEqual(json.loads(json.dumps(result)),
                         dict(ok=True, triangle=True, matches=3, near=3, edges=3))
        self.assertEqual(w.assess('src', 'dst', np.linalg.inv(self.T)), result)
        self.assertFalse(w.assess('src', 'dst', self.T)['ok'])

    def test_tied_appearance_cannot_be_resolved_by_pose(self):
        for repeated in (True, False):
            desc = self.dino.copy()
            desc[0] = desc[1]
            a, b = (desc, self.dino) if repeated else (self.dino, desc)
            result = _match((self.target, a), (self.source, b), self.T)
            self.assertEqual(result['matches'], 1)
            self.assertFalse(result['ok'])

    def test_require_absolute_and_relative_appearance(self):
        scores = np.array([[.80, .75], [.79, .10], [.95, .949], [1., 1.]])
        _, accepted = _distinct(scores)
        np.testing.assert_array_equal(accepted, [True, False, False, False])

    def test_three_inliers_need_all_three_edges_for_triangle(self):
        self.source[2] = [5., 2, 0]
        self.target[2] = [0., 6, .2]
        result = _match((self.target, self.dino), (self.source, self.dino), self.T)
        self.assertEqual(result['near'], 3)
        self.assertEqual(result['edges'], 2)
        self.assertTrue(result['ok'])
        self.assertFalse(result['triangle'])

    def test_pose_and_baseline_requirements(self):
        def check():
            return _match((self.target[:2], self.dino[:2]),
                          (self.source[:2], self.dino[:2]), self.T)

        self.assertTrue(check()['ok'])
        self.assertFalse(check()['triangle'])
        self.target[1, 2] += .51
        self.assertEqual(check()['near'], 1)
        self.target[1, 2] -= .51
        self.target[1, 1] += .4
        self.assertEqual(check()['near'], 2)
        self.assertFalse(check()['ok'])
        self.target[1, 1] -= 2.4
        self.source[1, 0] -= 2.
        self.assertFalse(check()['ok'])

    def test_window_owner_radius_and_upright_exclusion(self):
        centres = [dict(key=str(i), t=t*10**9, body=np.eye(4),
                        objects=[dict(xy=np.array([2., 1.]), width=.4)])
                   for i, t in enumerate([0, 10, 60, 61])]
        frames = [dict(id=str(i), T_local_camera=np.eye(4), surfaces=[]) for i in range(4)]
        frames[0]['T_local_camera'][0, 3] = 2.
        frames[0]['surfaces'] = [
            part('seed', [.2, 1, 4]), part('outside', [13, 1, 1]),
            part('same', [6, 2, 1], 'm'), part('closer', [3, 2, 1], 'm'),
            part('behind', [2, 2, -1]), dict(part('preview', [3, 3, 1]), recognition_only=True)]
        frames[2]['surfaces'] = [part('at_limit', [6, 2, 1])]
        frames[3]['surfaces'] = [part('late', [1, 1, 1])]
        points, vectors = dict(_submaps(centres, frames))['0']
        np.testing.assert_allclose(points, [[5., 2, 1], [6., 2, 1]])
        np.testing.assert_allclose(vectors, [[0., 1], [0., 1]])

    def test_empty_bank(self):
        centre = dict(key='0', t=0, body=np.eye(4), objects=[])
        frame = dict(id='0', T_local_camera=np.eye(4), surfaces=[])
        empty = dict(_submaps([centre], [frame]))['0']
        self.assertFalse(_match(empty, (self.source, self.dino), self.T)['ok'])


if __name__ == '__main__':
    unittest.main()
