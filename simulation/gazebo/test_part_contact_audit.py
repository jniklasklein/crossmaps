import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from score_part_contacts import certificate_rays


class ContactAuditTest(unittest.TestCase):
    def test_uses_only_reciprocal_contact_subset_and_estimated_geometry(self):
        # Each surface includes one unrelated return well outside the contact.
        p=np.array([[0,0,1],[0,.1,1],[1,0,1]],dtype=float)
        q=np.array([[.41,0,1],[.41,.1,1],[0,.5,1]],dtype=float)
        left=dict(id='one',submap_id='s1',T_submap_camera=np.eye(4),surfaces=[dict(local_id='u',points_camera=p)])
        right=dict(id='two',submap_id='s2',T_submap_camera=np.eye(4),surfaces=[dict(local_id='v',points_camera=q)])
        trans=np.eye(4); trans[0,3]=-.4
        b=SimpleNamespace(submaps={'s1':dict(T_world_submap=np.eye(4)),'s2':dict(T_world_submap=trans)})
        row=dict(local_ids=['u','v'],frames=['one','two'],hits=[2,2])
        seen=certificate_rays(row,{'one':left,'two':right},b)
        for (f,r),expect in zip(seen,(p[:2],q[:2])):np.testing.assert_allclose(r,expect)
        with self.assertRaises(ValueError):
            certificate_rays(dict(row,hits=[3,3]),{'one':left,'two':right},b)
