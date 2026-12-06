import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from part_cues import patch_descriptors, separation


class PatchEvidenceTests(unittest.TestCase):
    def test_projection_uses_letterbox_and_unique_tokens(self):
        tokens=np.eye(16,dtype=float).reshape(4,4,16)
        dense={'features':tokens,'meta':dict(orig_w=4,orig_h=2,scale_x=2,scale_y=2,
            offset_x=0,offset_y=2,patch_size=2)}
        p=np.array([[.1,.1,1],[.2,.1,1],[1.5,.2,1],[-1,0,1],[3,0,-1]])
        avg,click,cells=patch_descriptors(dense,p,np.eye(3))
        self.assertEqual(cells,{4,5})
        np.testing.assert_equal(avg,(tokens[1,0]+tokens[1,1])/2)
        np.testing.assert_equal(click,tokens[1,0])
        self.assertIsNone(patch_descriptors(dense,p[-2:],np.eye(3)))

    def test_auc_ties_count_half(self):
        self.assertEqual(separation([.5],[.5,.4]),.75)
        self.assertIsNone(separation([],[.1]))
