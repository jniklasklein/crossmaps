import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_repeatable_detail_arm import expand_measured
from warp_repeatable_details import RepeatableDetails


class RepeatableDetailsTests(unittest.TestCase):
    def setUp(self):
        self.bgr=np.zeros((80,80,3),np.uint8)
        self.mask=np.zeros((20,20),bool);self.mask[3:9,4:10]=True
        self.z=np.where(self.mask,1.,2.).astype(np.float32).repeat(4,0).repeat(4,1)
        self.K=np.array([[100,0,40],[0,100,40],[0,0,1.]],float)
        self.native=np.empty((0,20,20),bool)
        self.policy=RepeatableDetails()

    def view(self,stamp,available=None,native=None):
        m=self.mask if available is None else available
        bank=np.array([m])
        with patch('warp_repeatable_details.predict',return_value=(bank,np.ones(1),None)):
            return self.policy.select(self.bgr,self.z,self.K,np.eye(4),stamp,
                                      self.native if native is None else native)

    def test_requires_fresh_independent_region_and_abstains_after_gap(self):
        self.assertEqual(len(self.view(1)),0)
        np.testing.assert_array_equal(self.view(330000001)[0],self.mask)
        self.assertEqual(len(self.view(660000001,available=np.zeros_like(self.mask))),0)
        self.assertEqual(len(self.view(990000001)),0)   # cannot reseed from its own proposal
        self.assertEqual(len(self.view(3000000001)),0)

    def test_claimed_detection_is_not_duplicated(self):
        self.view(1);self.assertEqual(len(self.view(330000001,native=self.mask[None])),0)

    def test_expand_excludes_changed_or_missing_surface(self):
        z=self.z.copy();z[17,20]=np.nan;z[17,21]=2.
        result=expand_measured(self.mask[None],z)[0]
        self.assertTrue(result[16,20]);self.assertFalse(result[17,20]);self.assertFalse(result[17,21])
