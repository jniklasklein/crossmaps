import unittest

import cv2
import numpy as np

from segment_prompts import detail_prompts


class DetailPromptTests(unittest.TestCase):
    def test_only_missing_region_interior_is_sampled(self):
        rgb = np.zeros((160,240,3),np.uint8)
        rgb[40:61,30:51]=(215,80,40)
        rgb[80:101,120:141]=(40,90,200)
        grid = np.array([[40,50],[180,120]])
        prompts = detail_prompts(rgb,grid)
        self.assertEqual(prompts.shape,(1,2))
        x,y = prompts[0]
        self.assertLess(abs(x-130),4)
        self.assertLess(abs(y-90),4)
        for p in prompts.astype(int):
            self.assertTrue(rgb[p[1],p[0]].any())

    def test_fixed_budget_and_no_uniform_prompts(self):
        rgb = np.full((240,400,3),140,np.uint8)
        self.assertEqual(detail_prompts(rgb,[]).shape,(0,2))
        for y in range(12,225,24):
            for x in range(12,385,25):
                cv2.circle(rgb,(x,y),7,(20,165,200),-1)
        all_prompts = detail_prompts(rgb,[],budget=10000)
        self.assertEqual(all_prompts.shape,(12,2))
        np.testing.assert_array_equal(detail_prompts(rgb,[],budget=4),all_prompts[:4])
        self.assertEqual(detail_prompts(rgb,[],budget=0).shape,(0,2))
        self.assertEqual(detail_prompts(rgb[:1],[]).shape,(0,2))


if __name__=='__main__':
    unittest.main()
