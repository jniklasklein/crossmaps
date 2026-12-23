import unittest
from unittest.mock import patch

import numpy as np

from collab_scene_context import assess
from collab_context_history import History, MajorityHistory
from collab_context_admission import status


def view(uid, robot, x_positions=(), depths=None):
    k = np.array([[160.,0.,120.],[0.,160.,80.],[0.,0.,1.]])
    frame = dict(id=uid, source_id=robot, robot_id=robot, K=k, T_local_camera=np.eye(4),
                 rgb=np.full((160,240,3),110,np.uint8),depth=np.full((160,240),3.,np.float32),
                 surfaces=[])
    for i,x in enumerate(x_positions):
        z = depths[i] if depths else 2.
        u = round(120+160*x/z)
        frame['depth'][67:94,u-12:u+13] = z
        p = np.array([[x+dx,dy,z] for dx in np.linspace(-.08,.08,6)
                      for dy in np.linspace(-.08,.08,6)])
        frame['surfaces'].append(dict(quality=.9,points_camera=p,dino=np.eye(6)[i]))
    return frame


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.x = [-.6,0.,.6]
        self.a = view('a1','a',self.x)
        self.b = view('b1','b')
        self.I = np.eye(4)

    def test_conflict_requires_distributed_nodes_not_fragments(self):
        conflict = assess(self.a,self.b,self.I)
        self.assertTrue(conflict['veto'])
        self.assertEqual(conflict['free'],3)
        self.assertEqual(conflict,assess(self.b,self.a,self.I))
        for patch in self.a['surfaces']:
            patch['entity_id']='same-object'
        veto = assess(self.a,self.b,self.I)
        self.assertTrue(veto['node_veto'])
        self.assertFalse(veto['veto'])
        nearby = view('a2','a',[-.32,0.,.32])
        self.assertFalse(assess(nearby,self.b,self.I)['veto'])

    def test_occlusion_missing_measurements_and_distant_points_unknown(self):
        for z in [1.5, np.nan, 0., np.inf]:
            self.b['depth'][:] = z
            self.assertEqual(assess(self.a,self.b,self.I)['tested'],0)
        self.b['depth'][:] = 3.
        offset = self.I.copy()
        offset[0,3] = 4.
        self.assertEqual(assess(self.a,self.b,offset)['tested'],0)

    def test_one_moved_object_and_global_exposure_are_tolerated(self):
        match = view('b2','b',self.x)
        match['rgb'][:] = [40,110,220]
        self.assertEqual(assess(self.a,match,self.I)['conflicts'],0)
        match['depth'][:,:90] = 3.
        self.assertFalse(assess(self.a,match,self.I)['veto'])

    def test_uniform_position_relabeling_and_reversed_pose(self):
        pose = self.I.copy()
        pose[0,3] = .15
        pose[2,3] = .05
        self.assertEqual(assess(self.a,self.b,pose),assess(self.b,self.a,np.linalg.inv(pose)))

    def test_history_respects_receipt_and_source_boundaries(self):
        older = view('a0','a',self.x)
        query = view('a','a')
        source = query['id'],self.b['id'],self.I
        allowed = History([older,self.b,query]).assess(*source)
        self.assertTrue(allowed['veto'])
        self.assertFalse(allowed['pair_veto'])
        future = History([self.b,query,older]).assess(*source)
        self.assertTrue(future['abstain'])
        self.assertFalse(future['veto'])
        older['source_id']='previous-session'
        self.assertEqual(future,History([older,self.b,query]).assess(*source))

    def test_history_positive_edge_and_unsupported_singleton(self):
        yes = view('b2','b',self.x)
        left = view('a2','a',[-.6])
        good = History([yes,self.a]).assess('a1','b2',self.I)
        self.assertTrue(good['supported'])
        self.assertFalse(good['abstain'] or good['veto'])
        thin = History([yes,left]).assess('a2','b2',self.I)
        self.assertTrue(thin['abstain'])
        self.assertFalse(thin['veto'])

    def test_strict_majority_only_applies_to_propagated_checks(self):
        trial = MajorityHistory([self.a,self.b])
        with patch('collab_context_history.pair_check') as check:
            for triangle, count, veto in [(True,3,False),(True,4,True),(False,5,False)]:
                check.return_value = dict(veto=triangle,conflicts=count,tested=6)
                self.assertEqual(trial._contradiction('a1','b1',self.I),veto)
            check.return_value = dict(veto=True,conflicts=3,tested=6)
            self.assertTrue(trial.assess('a1','b1',self.I)['veto'])

    def test_admission_withholds_sparse_pairs_but_never_overrules_a_conflict(self):
        self.assertEqual(status(dict(veto=False,pair_tested=2,supported=False)),'wait')
        self.assertEqual(status(dict(veto=False,pair_tested=3,supported=False)),'eligible')
        self.assertEqual(status(dict(veto=False,pair_tested=1,supported=True)),'eligible')
        self.assertEqual(status(dict(veto=True,pair_tested=5,supported=True)),'contradicted')
