import unittest
import numpy as np

from collab_registered_links import registered_certificates
from test_collab_compact_links import make_scene


def scene(**kwargs):
    b,entities=make_scene(**kwargs)
    for e in entities.values():
        if e['robot_id']=='A':e['frames']=['A:0']
    b.keyframes['A:1']['surfaces']=[]
    transform=np.linalg.inv(b.keyframes['B:0']['T_submap_camera'])@b.keyframes['A:0']['T_submap_camera']
    b.constraints={'ab':dict(id='ab',kind='loop',state='accepted',active=True,corroborations=2,
                 source_frame='A:0',target_frame='B:0',T_targetcamera_sourcecamera=transform)}
    return b,entities


class HeldView(unittest.TestCase):
    def test_real_pair_order_including_reverse_registration(self):
        b,e=scene()
        for _ in range(2):
            links=registered_certificates(b,e,set())
            self.assertEqual({tuple(w['members']) for w in links},{('A/mask:part:0','B/E0'),('A/mask:part:1','B/E1')})
            for w in links:
                self.assertEqual(w['confirmation_method'],'registered_held_view')
                self.assertEqual(w['held_member'],w['members'][0])
                self.assertEqual({tuple(p['frames']) for p in w['capture_examples']},{('A:0','B:0'),('A:0','B:1')})
                self.assertEqual(w['direct_factor'],'ab')
            edge=b.constraints['ab']
            edge['source_frame'],edge['target_frame']=edge['target_frame'],edge['source_frame']
            edge['T_targetcamera_sourcecamera']=np.linalg.inv(edge['T_targetcamera_sourcecamera'])

    def test_wrong_pose_stationary_manual_revoked_or_over_budget_abstain(self):
        b,e=scene(moving=False)
        self.assertFalse(registered_certificates(b,e,set()))
        for args in ({'active':False},{'operator_decision':True},{'corroborations':1},{'kind':'anchor'}):
            b,e=scene();b.constraints['ab'].update(args)
            self.assertFalse(registered_certificates(b,e,set()))
        b,e=scene();self.assertFalse(registered_certificates(b,e,set(),pair_budget=1))
        b.constraints['ab']['T_targetcamera_sourcecamera'][0,3]+=.16
        self.assertFalse(registered_certificates(b,e,set()))

    def test_later_free_space_veto_but_occlusion_is_not_disappearance(self):
        b,e=scene()
        b.keyframes['A:1']['depth'][:]=2.5
        self.assertFalse(registered_certificates(b,e,set()))
        for depth in (.5,np.nan):
            b.keyframes['A:1']['depth'][:]=depth
            self.assertEqual(len(registered_certificates(b,e,set())),2)

    def test_veto_alias_and_already_owned_patch(self):
        b,e=scene()
        e['B/rival']=dict(e['B/E0'],local_id='other')
        for f in b.keyframes.values():
            if f['robot_id']=='B':f['surfaces'].append(dict(f['surfaces'][0],entity_id='other',local_id='alias'))
        self.assertEqual([w['members'] for w in registered_certificates(b,e,set())],[['A/mask:part:1','B/E1']])
        self.assertFalse(registered_certificates(b,e,{'B/E1'}))
