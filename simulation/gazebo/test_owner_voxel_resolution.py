import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'probes'))
from audit_owner_voxel_resolution import summarize, boundary_candidates


class OwnerResolutionTests(unittest.TestCase):
    def test_subdivide_only_after_two_measured_multicolour_captures(self):
        origin=np.zeros(3); upper=np.ones(3)
        xyz=np.array([[.1,.1,.1]]*4 + [[.5,.5,.5]]*4)
        rgb=np.array([[20]*3,[220]*3]*2 + [[20]*3]*4)
        self.assertFalse(boundary_candidates([(xyz,rgb)],origin,upper)['color'])
        self.assertEqual(boundary_candidates([(xyz,rgb)]*2,origin,upper)['color'],{0})

    def test_rgbd_splits_a_depth_double_layer_but_not_a_sloping_plane(self):
        t=np.array([[x,y,z] for x in (.02,.11) for y in (.02,.11) for z in (.02,.11)])
        sloped=np.column_stack((t[:,0]+.31,t[:,1],t[:,0]*.75))
        xyz=np.vstack((t,sloped));rgb=np.ones((len(xyz),3))*60
        split=boundary_candidates([(xyz,rgb)]*2,np.zeros(3),np.ones(3))
        self.assertFalse(split['color']); self.assertEqual(split['rgbd'],{0})

    def test_repeated_rays_count_as_returns_but_not_new_cells(self):
        # Cell 4 has crate/pot 3:2; cell 5 is entirely pot.
        result=summarize(np.array([4,4,4,4,4,5,5]),np.array([1,1,1,2,2,2,2]),['floor','crate','pot'])
        self.assertEqual(result['occupied_voxels'],2)
        self.assertEqual(result['mixed_voxels'],1)
        self.assertEqual(result['samples_in_mixed_voxels'],5)
        self.assertEqual(result['unavoidable_mislabeled'],2)
        self.assertEqual(result['per_instance']['pot'],dict(samples=4,in_mixed=2))

    def test_labels_on_separate_depth_layers_do_not_conflict(self):
        result=summarize(np.array([19,20,19]),np.array([1,2,1]),['background','slat','pot'])
        self.assertEqual(result['mixed_voxels'],0)
        self.assertEqual(result['unavoidable_mislabeled'],0)
