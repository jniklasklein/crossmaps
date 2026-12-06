"""Keep the diagnostic's per-gate and oracle-pose interpretation honest."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from diagnose_furnishing_links import appearance_span, oracle_points, pair_metrics, pure_owner_funnel


class FurnishingDiagnosticTests(unittest.TestCase):
    def setUp(self):
        from collab_backend import Backend
        self.b=Backend()
        pts=np.array([[x*.04,y*.04,1.] for x in range(6) for y in range(6)])
        self.obs=dict(points=pts,clip=np.array([1.,0.]),witness_points={'f':pts},
                      feature_space_id='s',dino=np.array([1.,0.]),
                      witness_appearance={'f':dict(dino=np.array([1.,0.]),clip=np.array([1.,0.]))})

    def test_excellent_geometry_does_not_mask_pooled_appearance_failure(self):
        other=dict(self.obs,dino=np.array([0.,1.]))
        report=pair_metrics(self.b,self.obs,other)
        self.assertEqual(report['pooled_overlap'],1.)
        self.assertEqual(report['first_gate'],'pooled DINO')

    def test_oracle_changes_geometry_but_does_not_change_identity_or_descriptors(self):
        eye=np.eye(4); move=np.eye(4);move[0,3]=1.
        self.b.keyframes={'f':dict(submap_id='s',T_submap_camera=eye)}
        self.b.submaps={'s':dict(T_world_submap=move)}
        corrected=oracle_points(self.obs,self.b,{'f':dict(T_world_camera=eye)})
        np.testing.assert_allclose(corrected['witness_points']['f'],self.obs['points']-np.array([1.,0.,0.]))
        self.assertIs(corrected['witness_appearance'],self.obs['witness_appearance'])
        np.testing.assert_array_equal(self.obs['points'],self.obs['witness_points']['f'])

    def test_capture_descriptor_is_not_backfilled_from_historical_memory(self):
        self.assertIsNone(appearance_span([{'dino':np.ones(2)}],[{'dino':np.ones(2)}],'capture_dino'))

    def test_funnel_cannot_count_a_mixed_source_or_double_count_fragments(self):
        rows=dict(crates=dict(competing_truth_labels=dict(rover_a={'1':{'crates':4},'2':{'crates':3}},
                                                         rover_b={'8':{'crates':1,'lamp':1}}),
                             pairs=[dict(A='1',B='8',first_gate='pooled DINO'),
                                    dict(A='2',B='8',first_gate='pooled CLIP')]))
        self.assertEqual(pure_owner_funnel(rows),{'no pure owners on both sides':['crates']})
        rows['crates']['competing_truth_labels']['rover_b']['8']={'crates':4}
        self.assertEqual(pure_owner_funnel(rows),{'pooled CLIP':['crates']})


if __name__=='__main__':
    unittest.main()
