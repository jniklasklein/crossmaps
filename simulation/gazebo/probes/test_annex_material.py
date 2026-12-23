"""Annex fixed-material replay: no new ranking, transform or gate."""
import unittest
from unittest.mock import patch

import numpy as np

from annex_material import counts, filtered, promotions, vetoed
from test_annex_negative import examples


class MaterialReplayTests(unittest.TestCase):
    @patch('annex_material.contradiction',return_value=True)
    def test_target_first_then_inverse_and_only_passing(self, veto):
        jobs,data,grid = examples()
        p = jobs[1]
        q,t = p
        T = grid[p]['T_target_source']
        self.assertNotEqual(T[0,3],0.)
        vetoed(grid[p],data[q],data[t])
        self.assertEqual(veto.call_count,2)
        fwd,rev = [call.args for call in veto.call_args_list]
        self.assertIs(fwd[0],data[t])
        self.assertIs(fwd[1],data[q])
        self.assertIs(rev[0],data[q])
        self.assertIs(rev[1],data[t])
        np.testing.assert_allclose(fwd[2],T)
        np.testing.assert_allclose(rev[2],np.linalg.inv(T))
        self.assertFalse(vetoed(dict(ok=False),data[q],data[t]))
        self.assertEqual(veto.call_count,2)

    def test_actual_two_materials_and_uniform_gain(self):
        image = np.full((288,384,3),[72,94,105],np.uint8)
        f = dict(rgb=image,depth=np.ones(image.shape[:2],np.float32),K=np.eye(3))
        t = dict(f,rgb=image.copy())
        t['rgb'][:,:,2] //= 2
        fit = dict(ok=True,T_target_source=np.eye(4))
        self.assertFalse(vetoed(fit,f,t))
        t['rgb'][:,:180] = [143,66,100]
        self.assertTrue(vetoed(fit,f,t))

    @patch('annex_material.contradiction',side_effect=[False,False,True,True])
    def test_no_new_candidates_and_identical_block_separation(self, veto):
        jobs,data,raw = examples()
        correct = {jobs[0]}
        after = filtered(raw,data)
        delta = counts(jobs,raw,after,correct)
        self.assertEqual(delta['vetoed_true'],0)
        self.assertEqual(delta['vetoed_false'],1)
        self.assertTrue(raw[jobs[1]]['ok'])
        self.assertEqual(promotions(jobs,data,raw,correct)['false_promotions'],1)
        self.assertEqual(promotions(jobs,data,after,correct)['false_promotions'],0)
        data['b2']['block']=2
        self.assertEqual(promotions(jobs,data,raw,correct)['false_promotions'],0)
