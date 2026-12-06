import unittest

import numpy as np

from collab_part_groups import mask_pairs_from_pixels, part_groups, part_mask_requests


def block(x,z=.8):
    xx,yy,zz=np.meshgrid(np.linspace(-.08,.08,4),np.linspace(-.04,.04,3),np.linspace(-.07,.07,3))
    return np.column_stack((xx.ravel()+x,yy.ravel(),zz.ravel()+z)).astype('f')


def capture(i,surfaces,session='trial',motion=True):
    t=np.eye(4)
    if motion:
        t[1,3]=.17*i
    return dict(id=f'f{i}',seq=i,stamp_ns=(i+1)*10**9,robot_id='A',session_id=session,
                feature_space_id='v',T_local_camera=t,surfaces=[dict(local_id=sid,entity_id=eid,
                    points_camera=points-t[:3,3],dino=np.array(dino,dtype='f'),quality=.9)
                    for sid,eid,points,dino in surfaces])


def rows(x=.035,child=None):
    return [('whole','born',block(0),[1,0]),('part',child,block(x),[.99,.02])]


class TestPartGroups(unittest.TestCase):
    def test_two_views_can_bind_never_assigned_or_alias_existing_without_mutating(self):
        for raw in (None,'other'):
            fs=[capture(i,rows(child=raw)) for i in range(3)]
            self.assertEqual(part_groups(fs),{(f'f{i}','part'):'born' for i in range(3)})
            self.assertEqual(fs[0]['surfaces'][1]['entity_id'],raw)

    def test_neighbor_has_great_dino_and_adjacent_measured_returns_but_separating_gap(self):
        fs=[capture(i,rows(.18)) for i in range(3)]
        self.assertTrue(part_groups(fs,mode='dino'))
        self.assertFalse(part_groups(fs))
        self.assertFalse(part_groups(fs,mode='geometry'))

    def test_geometry_without_appearance_and_one_parked_pose_do_not_confirm(self):
        surfaces=rows()
        surfaces[1]=('part',None,block(.035),[0,1])
        fs=[capture(i,surfaces) for i in range(3)]
        self.assertFalse(part_groups(fs))
        self.assertTrue(part_groups(fs,mode='geometry'))
        self.assertFalse(part_groups([capture(i,rows(),motion=False) for i in range(3)]))

    def test_requires_born_anchor_and_competing_parts_abstain(self):
        all_new=[('x',None,block(0),[1,0]),('y',None,block(.01),[1,0])]
        self.assertFalse(part_groups([capture(i,all_new) for i in range(3)]))
        competitive=rows()+[('third',None,block(.035),[.99,.02])]
        self.assertFalse(part_groups([capture(i,competitive) for i in range(3)]))

    def test_dims_and_sessions_isolated_and_ambiguous_assigned_track_skipped(self):
        fs=[capture(i,rows()) for i in range(3)]
        fs[1]['feature_space_id']='different'
        fs[2]['session_id']='reset'
        self.assertFalse(part_groups(fs))
        fs=[capture(i,rows(child=str(i))) for i in range(3)]
        self.assertFalse(part_groups(fs))

    def test_rebuilding_with_separating_observations_is_reversible(self):
        fs=[capture(i,rows()) for i in range(3)]
        self.assertTrue(part_groups(fs))
        for f in fs:
            f['surfaces'][1]['points_camera']+=np.array([1,0,0])
        self.assertFalse(part_groups(fs))

    def test_two_independent_enclosing_masks_enable_metric_parts_not_just_overlap(self):
        fs=[capture(i,rows(.18)) for i in range(3)]
        self.assertEqual(set(part_mask_requests(fs)),{'f0','f1','f2'})
        yes=dict(local_ids=['whole','part'],joint=True,separate=False)
        for f in fs[:1]:
            f['part_mask_pairs']=[yes]
        self.assertFalse(part_groups(fs))
        fs[1]['part_mask_pairs']=[yes]
        self.assertEqual(part_groups(fs),{(f'f{i}','part'):'born' for i in range(3)})
        fs[2]['part_mask_pairs']=[dict(local_ids=['whole','part'],joint=False,separate=True)]
        self.assertFalse(part_groups(fs))
        far=[capture(i,rows(.42)) for i in range(3)]
        for f in far: f['part_mask_pairs']=[yes]
        self.assertFalse(part_groups(far))

    def test_separation_outside_positive_history_still_vetoes(self):
        fs=[capture(i,rows()) for i in range(20)]
        self.assertTrue(part_groups(fs))
        fs[1]['part_mask_pairs']=[dict(local_ids=['whole','part'],joint=False,separate=True)]
        self.assertFalse(part_groups(fs))

    def test_shared_mask_is_not_sufficient_when_neighbor_peers_or_third_surface_explains_it(self):
        def mask(x0,x1):
            m=np.zeros((100,100),bool); m[20:31,x0:x1]=True
            return m
        def points(m):
            y,x=np.where(m); return np.column_stack((x,y))
        a,b,c=mask(20,30),mask(31,41),mask(24,35)
        common=mask(20,41)
        two={'1':points(a),'2':points(b)}
        self.assertEqual(mask_pairs_from_pixels([common],two),
                         [dict(local_ids=['1','2'],joint=True,separate=False)])
        self.assertEqual(mask_pairs_from_pixels([a,b,common],two),
                         [dict(local_ids=['1','2'],joint=False,separate=True)])
        self.assertEqual(mask_pairs_from_pixels([common],dict(two,third=points(c))),[])
        self.assertEqual(mask_pairs_from_pixels([np.ones_like(common)],two),[])
        self.assertEqual(mask_pairs_from_pixels([a],two),[])


if __name__=='__main__':
    unittest.main()
