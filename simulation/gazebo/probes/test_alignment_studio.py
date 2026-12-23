"""Protocol invariants for the independent, generated studio fixture."""
import unittest

import numpy as np

import alignment_studio as studio
from benchmark_alignment import grade, error
from collab_retrieval_exchange import _compact_summary, _encode_evidence
from collab_geometry import verify_rgbd


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames,cls.gt = studio.captures()

    def test_axial_depth_uses_nearest_face_in_either_draw_order(self):
        image = np.full((16,16,3),200,np.uint8)
        background = ((-5,3,-2),(5,3.2,4),image)
        foreground = ((-.2,2,.6),(.2,2.1,1.),image//2)
        for layers in ((background,foreground),(foreground,background)):
            _,depth = studio._render(studio._pose(0.,.6,0),layers)
            self.assertAlmostEqual(depth[135,240],1.4,places=5)
            self.assertAlmostEqual(depth[135,20],2.4,places=5)

    def test_local_observations_and_grid_patches(self):
        self.assertEqual(len({f['id'] for f in self.frames}),32)
        self.assertTrue(np.all(np.diff([f['arrival_s'] for f in self.frames])>0))
        for f in self.frames:
            self.assertEqual(f['depth'].dtype,np.float32)
            self.assertEqual(f['depth'].shape,f['rgb'].shape[:2])
            self.assertNotIn('T_world_camera',f)
            if f['seq']==1:
                np.testing.assert_allclose(f['T_local_camera'],np.eye(4),atol=1e-8)
            self.assertEqual(len(f['surfaces']),24)
            for s in f['surfaces']:
                self.assertNotIn('entity_id',s)
                self.assertTrue(s['local_id'].startswith(f['id']))
                self.assertTrue(np.isfinite(s['dino']).all())

    def test_identical_studios_are_information_theoretic_negative(self):
        aliases,truth = studio.captures('alias')
        for f,twin in zip(self.frames,aliases,strict=True):
            np.testing.assert_array_equal(twin['global_descriptor'],f['global_descriptor'])
            self.assertEqual(_compact_summary(twin),_compact_summary(f))
            self.assertEqual(_encode_evidence(twin),_encode_evidence(f))
            expected = 0 if f['robot_id']=='rover_a' else 18
            observed = truth[f['id']][0,3] - self.gt[f['id']][0,3]
            self.assertAlmostEqual(observed,expected)

    def test_moved_racks_are_visible_only_on_second_survey(self):
        moved,truth = studio.captures('moved')
        for f,changed in zip(self.frames,moved,strict=True):
            np.testing.assert_array_equal(self.gt[f['id']],truth[f['id']])
            same = f['robot_id']=='rover_a'
            self.assertEqual(np.array_equal(f['depth'],changed['depth']),same)
            self.assertEqual(np.array_equal(f['rgb'],changed['rgb']),same)

    def test_real_verifier_recovers_camera_motion(self):
        q,t = self.frames[17],self.frames[14]
        check = verify_rgbd(q,t)
        self.assertTrue(check['ok'],check['reason'])
        expected = np.linalg.inv(self.gt[t['id']]) @ self.gt[q['id']]
        self.assertTrue(grade(error(check['T_target_source'],expected)))


if __name__ == '__main__':
    unittest.main()
