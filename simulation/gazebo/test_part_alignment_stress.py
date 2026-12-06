from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from stress_part_alignment import shift_maps,summarize


class AlignmentStressTests(unittest.TestCase):
    def test_shift_one_world_origin_not_cameras_or_original_maps(self):
        R=np.eye(4);R[:2,:2]=[[0.,-1.],[1.,0.]]
        b=SimpleNamespace(submaps={'a':dict(T_world_submap=np.eye(4)),'b':dict(T_world_submap=R)})
        fs=[dict(robot_id='rover_a',submap_id='a'),dict(robot_id='rover_b',submap_id='b')]
        moved=shift_maps(b,fs,.4,0.)
        self.assertIs(moved.submaps['a'],b.submaps['a'])
        self.assertIsNot(moved.submaps['b'],b.submaps['b'])
        np.testing.assert_allclose(moved.submaps['b']['T_world_submap'][:3,3],[.4,0.,0.])
        np.testing.assert_allclose(b.submaps['b']['T_world_submap'][:3,3],[0.,0.,0.])
        np.testing.assert_allclose(moved.submaps['b']['T_world_submap'][:3,:3],R[:3,:3])

    def test_allows_same_object_under_shift_and_identifies_actual_wrong_neighbor(self):
        c=dict(correct_links=1,wrong_links=1,unscored_links=0,structure_only_links=0,
            link_results=[dict(link='x',outcome='correct',truth=['book','book']),
                          dict(link='y',outcome='wrong',truth=['tank','pump'])])
        s=dict(entity_links=[dict(id='x',members=['a','b']),dict(id='y',members=['c','d'])])
        out=summarize(dict(collaborative=c),s,{'c':'tank'})
        self.assertEqual(out['correct_objects'],['book'])
        self.assertEqual(out['wrong'],[dict(endpoint_truth=['tank','pump'],previously_correct_object=['tank'])])
