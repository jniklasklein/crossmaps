import unittest
import numpy as np
from collab_part_tracklets import tracklet_overrides


def frame(i, x=0., delta=0., feature='a', other=False, eid=None):
    t=np.eye(4); t[0,3]=x
    xyz=np.array([[a*.04-x+delta,b*.04,1+.01*a] for a in range(4) for b in range(4)])
    part=dict(local_id='1',entity_id=eid,quality=.8,dino=np.array([1.,0.]),points_camera=xyz)
    return dict(id=str(i),stamp_ns=i*10**9,T_local_camera=t,robot_id='A',session_id='s',feature_space_id=feature,
                surfaces=[part]+([dict(part,local_id='2')] if other else []))


class TestTracklets(unittest.TestCase):
    def test_distinct_consistent_unowned_track_is_single_private_hypothesis(self):
        a,b=frame(1),frame(2,.2)
        result=tracklet_overrides([a,b],{})
        self.assertEqual(set(result),{('1','1'),('2','1')})
        self.assertEqual(len(set(result.values())),1)
        self.assertIsNone(a['surfaces'][0]['entity_id'])
        self.assertFalse(tracklet_overrides([a,dict(b,session_id='reset')],{}))

    def test_ambiguous_stale_or_owned_observations_abstain(self):
        for b in [frame(2,0.),frame(2,.2,.50),frame(2,.2,feature='b'),frame(2,.2,other=True),frame(2,.2,eid='existing')]:
            self.assertFalse(tracklet_overrides([frame(1),b],{}))
        self.assertFalse(tracklet_overrides([frame(1),frame(2,.2)],{('1','1'):'known'}))
