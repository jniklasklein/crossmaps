import unittest
from unittest.mock import Mock

import numpy as np

from maze_context import decisions, episodes, local_view, measurement_sha, summarize, SCORING


def frame(name):
    return dict(id=name,robot_id=name,feature_space_id="s",room=42,
                T_world_camera=np.eye(4),T_local_camera=np.eye(4),
                rgb=np.ones((16,16,3),np.uint8),depth=np.ones((16,16)),K=np.eye(3),
                surfaces=[dict(local_id='4',entity_id=owner,quality=1.,
                               dino=np.ones(384),clip=np.ones(512),points_camera=np.eye(3),
                               room=42) for owner in ('6','floor:1','mask:2','wall:3')])


class MazeContextTests(unittest.TestCase):
    def test_blind_annex_input(self):
        view = local_view(frame('a'))
        self.assertEqual(set(view),{'rgb','depth','K','surfaces','feature_space_id'})
        row, = view['surfaces']
        self.assertNotIn('room',row)
        self.assertNotEqual(row['entity_id'],'6')
        self.assertEqual(row['dino'].shape,(384,))
        self.assertEqual(row['clip'].shape,(512,))

    def test_only_passing_fits_in_original_direction(self):
        T = np.eye(4)
        T[0,3] = 2.
        grid = {('a','b'):dict(ok=True,T_target_source=T), ('c','b'):dict(ok=False)}
        calls = []
        def check(a,b,transform):
            calls.append(transform[0,3])
            return dict(veto=True,node_veto=False)
        out,_ = decisions([frame(k) for k in 'abc'],grid,check)
        self.assertEqual(calls,[2.])
        self.assertEqual(list(out),[('a','b')])
        self.assertTrue(out['a','b']['material_or_veto'])

    def test_redundant_true_hits_and_correlated_bad_fits(self):
        def decision(block):
            return dict(veto=block,node_veto=False,material=False,material_or_veto=block)
        rows = {k:decision(k in ('ab','cb','de')) for k in ('ab','ac','cb','de','df','ef')}
        stats = summarize(rows,{'ab','ac','cb'},[('de','df'),('df','ef')])
        arm = stats['arms']['veto']
        self.assertEqual((stats['true_queries'],stats['false_queries']),(2,2))
        self.assertEqual((arm['removed_correct'],arm['lost_true_queries']),(2,1))
        self.assertEqual((arm['blocked_false'],arm['blocked_bad_episodes']),(1,1))
        self.assertEqual(arm['remaining_false_queries'],2)
        with self.assertRaises(ValueError):
            summarize(rows,{'ab'},[('ab','de')])

    def test_reject_stale_prior(self):
        prior = dict(scoring=SCORING,runs=[dict(run='abc',grid_sha='stale')])
        with self.assertRaisesRegex(ValueError,'Unrelated'):
            episodes(prior,'abc',dict(grid='fresh'),[])

    def test_measurement_hash_includes_matcher_and_fit_not_module_inventory(self):
        path = Mock()
        def digest(data):
            path.read_bytes.return_value = data
            return measurement_sha(path)
        grid = b'{"baseline":{},"identity":{"matcher":3}}\n{"ok":true}\n'
        self.assertEqual(digest(grid),digest(grid.replace(b'{}',b'{"added_module":"hash"}')))
        self.assertNotEqual(digest(grid),digest(grid.replace(b'3',b'4')))
        self.assertNotEqual(digest(grid),digest(grid.replace(b'true',b'false')))

    def test_unmeasured_aliases_reported_as_missing(self):
        stats = summarize({},set())
        self.assertIsNone(stats['bad_episodes'])
        self.assertIsNone(stats['arms']['veto']['blocked_bad_episodes'])
