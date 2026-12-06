from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_part_masks import _subset, surface_pixels


class PartMaskReplayTests(unittest.TestCase):
    def test_project_source_supports_only_in_front_of_the_same_camera(self):
        xyz=[[1,1,2],[0,0,1],[-10,0,1],[0,0,-1],[0,np.nan,1],[50,50,1]]
        intrinsics=[[2,0,1],[0,2,1],[0,0,1]]
        np.testing.assert_array_equal(surface_pixels(xyz,intrinsics,4,4),[[2,2],[1,1]])
        self.assertEqual(surface_pixels(None,intrinsics,4,4).shape,(0,2))

    def test_frame_cap_is_per_rover_and_coverage_based(self):
        index={'a':{'robot_id':'A'},'b':{'robot_id':'A'},'c':{'robot_id':'B'}}
        req={'a':{('1','2')},'b':{('1','2'),('2','3')},'c':{('a','b')}}
        self.assertEqual(_subset(req,index,1),['b','c'])
