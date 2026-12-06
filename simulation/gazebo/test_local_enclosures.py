import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from score_local_enclosures import assess,view_status,independent_joint,crop_bounds
from replay_dense_observations import STRIDE


class ParentRules(unittest.TestCase):
    def test_crop_contains_its_own_point_even_at_image_boundaries(self):
        for w,h in [(960,540),(160,120)]:
            for px,py in [(0,0),(w-1,h-1),(w//2,h//2)]:
                x,y,cw,ch=crop_bounds(np.array([px,py]),w,h)
                self.assertTrue(0<=x<=px<x+cw<=w and 0<=y<=py<y+ch<=h)

    def test_co_visible_parts_in_separate_tight_masks_and_one_broad_mask(self):
        sizes=np.array([20,20,75])
        self.assertEqual(view_status((np.array([0,2]),20),(np.array([1,2]),20),sizes),'apart')
        self.assertEqual(view_status(None,(np.array([1]),20),sizes),'not_visible')

    def test_repeat_from_unchanged_view_and_conflicting_views(self):
        votes=[(1,'joint'),(2,'joint')]
        self.assertFalse(assess(votes,lambda a,b:False))
        self.assertTrue(assess(votes,lambda a,b:True))
        self.assertFalse(assess(votes+[(3,'apart'),(4,'apart')],lambda a,b:True))

    def test_solo_prompts_must_be_separate_and_agree_on_both_measured_children(self):
        depth=np.ones((12,12));view=(np.eye(4),np.diag([STRIDE,STRIDE,1]),depth)
        y,x=np.mgrid[2:5,2:5]
        cloud={k:np.column_stack([x.ravel()+dx,y.ravel(),np.ones(9)]) for k,dx in [('a',0),('b',3)]}
        prompts={'a':np.array([3,3])*STRIDE,'b':np.array([6,3])*STRIDE}
        joint=np.zeros_like(depth,dtype=bool);joint[2:5,2:8]=True
        left=joint.copy();left[:,5:]=False
        self.assertTrue(independent_joint('a','b',cloud,view,prompts,{'a':joint,'b':joint}))
        self.assertFalse(independent_joint('a','b',cloud,view,prompts,{'a':left,'b':joint}))
        self.assertFalse(independent_joint('a','b',cloud,view,dict.fromkeys(cloud,prompts['a']),dict.fromkeys(cloud,joint)))
        # Reject an otherwise convincing silhouette when the measured points are now occluded.
        self.assertFalse(independent_joint('a','b',cloud,(*view[:2],depth*.5),prompts,dict.fromkeys(cloud,joint)))
