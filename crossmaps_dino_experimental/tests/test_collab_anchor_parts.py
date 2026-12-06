import unittest
import numpy as np

from collab_anchor_parts import anchor_certificate, anchor_ok


def capture(robot, seq, x, texture):
    pose=np.eye(4); pose[0,3]=x
    return dict(robot_id=robot,session_id=robot+'-1',rgb_stamp_ns=seq*10**9,
                T_local_camera=pose,_view_thumbnail=np.full((4,6),texture,dtype=float))


def match(a,b, part_a='face',part_b='lid',**kw):
    return dict(dict(frames=[a,b],local_ids=[part_a,part_b],dino=.91,coverage=[.75,.69],
                     hits=[31,32],residual_m=.023,extent_m=[.19,.086],
                     whole_extent_m=[[.3,.21,.08],[.32,.18,.07]],
                     center_world=[.95,.20,.13]), **kw)


class TestStationaryPartAnchor(unittest.TestCase):
    def setUp(self):
        self.f={'a1':capture('A',1,0.,.20),'a2':capture('A',2,.002,.20),
                'b1':capture('B',1,.4,.1),'b2':capture('B',3,.61,.31)}
        self.w=[match('a1','b1'),match('a1','b2'),match('a2','b2')]

    def test_parallax_on_one_side_stable_anchor_on_other_and_exact_certificate(self):
        cert=anchor_certificate(self.w,self.f)
        self.assertEqual(cert['stationary_side'],0)
        self.assertEqual(cert['frames'],[['a1','b1'],['a1','b2'],['a2','b2']])
        reverse=[dict(w,frames=w['frames'][::-1],local_ids=w['local_ids'][::-1]) for w in self.w]
        self.assertEqual(anchor_certificate(reverse,self.f)['stationary_side'],1)

    def test_nearby_object_spill_and_changing_sibling_ids_are_not_repeated_evidence(self):
        mixed=[*self.w[:2], dict(self.w[2], center_world=[1.18,.2,.13])]
        self.assertFalse(anchor_ok(mixed,self.f))
        self.assertFalse(anchor_ok([*self.w[:2],dict(self.w[2],local_ids=['face','other_lid'])], self.f))
        self.assertFalse(anchor_ok([*self.w[:2],dict(self.w[2],coverage=[.9,.25])],self.f))

    def test_parked_repeats_or_different_parts_or_one_exposure_are_not_an_anchor(self):
        self.assertFalse(anchor_ok(self.w[:2],self.f))
        self.assertFalse(anchor_ok(self.w,{**self.f,'b2':capture('B',3,.4002,.35)}))
        self.assertFalse(anchor_ok(self.w,{**self.f,'b2':capture('B',3,.61,.10)}))
        self.assertFalse(anchor_ok(self.w,{**self.f,'a2':capture('A',1,.002,.20)}))

    def test_wall_floor_small_noisy_patch_and_hardware_session_isolation(self):
        self.assertFalse(anchor_ok([dict(w,whole_extent_m=[[2.,1.5,.01],[.32,.19,.07]]) for w in self.w],self.f))
        self.assertFalse(anchor_ok([dict(w,extent_m=[.3,.024]) for w in self.w],self.f))
        self.assertFalse(anchor_ok([dict(w,dino=np.nan) for w in self.w],self.f))
        self.assertFalse(anchor_ok(self.w,{**self.f,'a2':dict(self.f['a2'],session_id='A-2')}))


if __name__=='__main__':
    unittest.main()
