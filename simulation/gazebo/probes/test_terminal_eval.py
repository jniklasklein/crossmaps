from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from terminal_eval import (CACHE, all_pairs, blind, connectivity, context, freeze, jobs,
                           judge, policy, promote, read_grid)


def frame(key, offset=0.):
    robot = 'rover_'+key[0]
    T = np.eye(4)
    T[0,3] = offset
    rng = np.random.default_rng(int(key[1]))
    return dict(id=key,robot_id=robot,source_id=robot+':terminal',session_id=robot+'-session',
                feature_space_id='compatible',stamp_ns=int(key[1])*10**9,arrival_s=int(key[1]),
                T_local_camera=T,rgb=rng.integers(256,size=(48,64,3),dtype=np.uint8),
                depth=np.ones((48,64),np.float32),K=np.diag([50.,50.,1.]),
                global_descriptor=np.ones(384),surfaces=[])


def fixture():
    frames = [frame('b0'),frame('b1'),frame('a2'),frame('a3',.2),frame('c4'),frame('d5')]
    grid = {(q['id'],t['id']):dict(ok=False,reason='test_fail') for q,t in all_pairs(frames)}
    for q,t in [('a2','b0'),('a3','b1')]:
        grid[q,t] = dict(ok=True,reason='test_pass',translation_sigma=.1,rotation_sigma=.1,
                         T_target_source=frames[int(q[1])]['T_local_camera'].copy())
    return frames,grid


class Transfer(unittest.TestCase):
    def test_hash_binding_and_cache(self):
        self.assertIn('crossmaps_dino_experimental/collab_scene_context.py',policy())
        frames,grid = fixture()
        def verify(a,b,**recipe):
            self.assertEqual(recipe['min_inliers'],12)
            return grid[a['id'],b['id']]
        with TemporaryDirectory() as tmp, patch('terminal_eval.geometry.verify_rgbd',verify):
            folder = Path(tmp)
            freeze(folder,frames,workers=1)
            raw = read_grid(folder,frames)
            self.assertEqual(list(raw),list(grid))
            self.assertTrue(np.allclose(raw['a3','b1']['T_target_source'],frames[3]['T_local_camera']))
            with self.assertRaises(ValueError):
                read_grid(folder,frames[::-1])
            frames[0]['depth'][0,0] += 1
            with self.assertRaises(ValueError):
                read_grid(folder,frames)
            frames[0]['depth'][0,0] -= 1
            cache = folder/CACHE
            cache.write_bytes(cache.read_bytes().replace(b'test_pass',b'changed'))
            with self.assertRaises(ValueError):
                read_grid(folder,frames)

    def test_schedule_is_prefix_only_and_unchanged_under_peer_removal(self):
        frames = [frame(k) for k in ['a0','a1','a2','b3','c4','d5','a6']]
        self.assertEqual(jobs(frames[:4]),[('b3','a0'),('b3','a1')])
        self.assertEqual(jobs(frames[:6]),[p for p in jobs(frames) if p[0]!='a6'])
        self.assertEqual(jobs([f for f in frames if f['id'][0] in 'ab']),
                         [p for p in jobs(frames) if set(k[0] for k in p)=={'a','b'}])

    def test_independent_lanes_and_no_truth_for_decisions(self):
        frames,grid = fixture()
        veto = context(frames,grid)
        self.assertFalse(any(row['union'] for row in veto.values()))
        decisions = blind(frames,grid,veto)
        self.assertEqual(len(decisions),12)
        labels = {f['id']:dict(room=0,T_world_camera=f['T_local_camera'].copy()) for f in frames}
        def score():
            return judge(frames,grid,veto,decisions,labels)['fleets']
        scores = score()
        self.assertEqual([r['directions'] for r in scores],[2,6,12])
        for r in scores:
            self.assertEqual(r['isolated_cases'],1)
            self.assertEqual(r['eligible_directions']['correct_fit'],1)
            self.assertEqual(r['eligible_directions']['scheduled_isolated_correct'],1)
            self.assertEqual(r['arms']['union']['connectivity']['components'],len(r['robots'])-1)
            self.assertEqual(r['arms']['union']['first']['correct'],1)
            self.assertEqual(r['arms']['union']['isolated']['both_correct'],1)
        for k in ('a2','a3'):
            labels[k]['T_world_camera'][0,3] += 10.
        self.assertEqual(score()[-1]['arms']['union']['first']['wrong'],1)
        self.assertEqual(score()[-1]['arms']['union']['isolated']['both_wrong'],1)
        self.assertEqual(score()[-1]['arms']['union']['connectivity']['correct_links'],0)

    def test_correct_directions_do_not_double_count_links(self):
        counts = connectivity('abcd',[('a','c'),('c','a'),('d','a')])
        self.assertEqual(counts,dict(correct_links=2,components=2,largest_component=3))

    def test_one_veto_withholds_the_pair_only(self):
        frames,grid = fixture()
        veto = context(frames,grid)
        veto['a2','b0'].update(scene=True,union=True)
        decisions = blind(frames,grid,veto)
        labels = {f['id']:dict(room=0,T_world_camera=f['T_local_camera']) for f in frames}
        arms = judge(frames,grid,veto,decisions,labels)['fleets'][-1]['arms']
        self.assertEqual(arms['raw']['first']['correct'],1)
        self.assertEqual(arms['union']['first']['correct'],0)
        self.assertEqual(arms['depth'],arms['raw'])
        self.assertEqual(arms['union']['all_fits']['correct'],1)
        self.assertEqual(arms['raw']['all_fits']['checks'],arms['union']['all_fits']['checks'])

    def test_invalid_cohort_and_shared_origin(self):
        frames,grid = fixture()
        with self.assertRaises(ValueError):
            promote(frames,grid,[('a2','b0'),('c4','b0')])
        with self.assertRaises(ValueError):
            blind(frames,grid,{})
        frames[-1]['source_id']=frames[0]['source_id']
        with self.assertRaises(ValueError):
            context(frames,grid)
