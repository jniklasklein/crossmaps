import unittest
import numpy as np

from collab_membership import delayed_memberships, retained_surfaces


def frame(fid, t, eid, move=0., track='s', session='first', robot='A'):
    pts = np.arange(30, dtype=np.float32).reshape(-1,3)*.012
    return dict(id=fid, stamp_ns=t*10**9, surfaces=[dict(local_id=track, entity_id=eid,
                quality=1., dino=np.array([1.,0.]), points_camera=pts + move)],
                T_local_camera=np.eye(4), robot_id=robot, session_id=session, feature_space_id='v1')


class MembershipTests(unittest.TestCase):
    def test_crowded_capture_preserves_source_owners_then_floor_then_parts(self):
        bank=lambda ids:[dict(entity_id=i) for i in ids]
        native=bank([None,'mask:existing']+[str(i) for i in range(251)])
        extra=bank([f'mask:part:{i}' for i in range(30)])
        floor=bank(['floor:2'])
        self.assertEqual(retained_surfaces(extra+floor+native),native+floor+extra[:2])
        self.assertEqual(retained_surfaces(extra+floor),floor+extra[:24])

    def test_only_retrospective_no_evidence_mutation(self):
        unknown=frame('start',0,None)
        recorded=frame('later',8,'7')
        self.assertEqual(delayed_memberships([recorded,unknown,frame('missing',9,None)]),{('start','s'):'7'})
        self.assertIsNone(unknown['surfaces'][0]['entity_id'])

    def test_moved_objects_conflicts_long_gaps_and_source_boundaries(self):
        empty=frame('start',0,None)
        for others in ([frame('now',1,'7',1.)], [frame('now',1,'7'),frame('conflict',2,'8')],
                       [frame('now',21,'1')], [frame('now',2,'7',session='reset')],
                       [frame('now',2,'7',robot='B')], [frame('now',1,'7',track='other')]):
            self.assertEqual(delayed_memberships([empty,*others]), {})

    def test_pose_invariance_and_descriptor_veto(self):
        a,b=frame('one',0,None),frame('two',8,'4',.5)
        b['T_local_camera'][:3,3] = -.5
        self.assertEqual(len(delayed_memberships([a,b])),1)
        b['surfaces'][0]['dino']=np.array([0.,1.])
        self.assertFalse(delayed_memberships([a,b]))
