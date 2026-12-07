import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'probes'))
from warp_proposal_supply import distinct_pair, judge


class ProposalSupplyTests(unittest.TestCase):
    def test_one_mask_for_both_pots_is_not_two_clean_proposals(self):
        names = {1:'tile_atrium/terracotta_0', 2:'tile_atrium/terracotta_1'}
        gt = np.repeat([1, 2], 12).reshape(2, 12)
        joined = np.ones_like(gt, dtype=bool)
        obj, pair = judge(np.array([joined]), gt, names)
        self.assertEqual(obj[names[1]]['has_iou50'], 1)
        self.assertEqual(obj[names[1]]['has_clean_iou50'], 0)
        self.assertEqual(pair, dict(visible_pairs=1, with_two_clean_distinct_masks=0))
        _, pair = judge(np.array([gt==1, gt==2]), gt, names)
        self.assertEqual(pair['with_two_clean_distinct_masks'], 1)
        self.assertFalse(distinct_pair([0], [0]))

    def test_empty_bank_and_modeled_background(self):
        gt=np.array([[1]*12+[0]*12+[-1]*12])
        names={1:'test'}
        obj,_=judge(np.empty((0,*gt.shape),bool),gt,names)
        self.assertEqual(obj['test']['has_iou50'],0)
        obj,_=judge(np.ones((1,*gt.shape),bool),gt,names)
        self.assertEqual(obj['test']['best_iou'],.5)
