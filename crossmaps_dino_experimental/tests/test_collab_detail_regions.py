import unittest

import numpy as np

from collab_detail_regions import detail_regions


class DetailMaskTests(unittest.TestCase):
    def capture(self):
        bgr=np.full((160,240,3),100,np.uint8)
        z=np.full(bgr.shape[:2],3.,np.float32)
        left=np.zeros(z.shape,bool);left[40:115,30:99]=True
        right=np.zeros(z.shape,bool);right[40:115,99:170]=True
        bgr[left]=(70,120,190);bgr[right]=(190,120,70)
        z[left]=1.2;z[right]=1.45
        return bgr,z,left,right

    def test_bounded_does_not_join_neighbors_or_steal_existing_mask(self):
        b,z,left,right=self.capture();z[62:67,130:135]=np.nan
        new,scores=detail_regions(b,z,[left],2)
        self.assertTrue(new); self.assertLessEqual(len(new),2);self.assertEqual(len(new),len(scores))
        for m in new:
            self.assertFalse(np.any(m&left))
            self.assertFalse(np.any(m&~np.isfinite(z)))
        self.assertGreater(max(np.count_nonzero(m&right)/np.count_nonzero(right) for m in new),.75)
        self.assertEqual(detail_regions(b,z,[],0),([],[]))

    def test_color_on_flat_wall_is_not_an_occluding_object(self):
        b,z,_,_=self.capture()
        self.assertEqual(detail_regions(b,np.ones_like(z),[],12),([],[]))
