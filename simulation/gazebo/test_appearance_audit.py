import unittest

import numpy as np

from probes.appearance_audit import assess, stress


def plane():
    h,w=108,192
    y,x=np.mgrid[:h,:w]
    gray=(80+((x//6+y//8)%3)*12).astype(np.uint8)
    return dict(rgb=np.repeat(gray[:,:,None],3,axis=2),
                depth=np.full((h,w),2.,np.float32),
                K=np.array([[120.,0.,95.5],[0.,120.,53.5],[0.,0.,1.]]))


class AppearanceTests(unittest.TestCase):
    def test_broad_chroma_disagreement_not_brightness_or_local_objects(self):
        a=plane()
        paint=dict(a,rgb=a['rgb'].copy())
        paint['rgb'][:48,:]=[150,135,50]
        self.assertEqual(assess(a,paint,np.eye(4))['verdict'],'contradiction')
        for kind in ('exposure','foreground','recolor_patch'):
            self.assertEqual(assess(a,stress(a,kind),np.eye(4))['verdict'],'no_veto')

    def test_without_depth_or_mutual_visibility_cannot_vote(self):
        a=plane()
        z=dict(a,rgb=np.full_like(a['rgb'],[30,140,40]),depth=np.zeros_like(a['depth']))
        for depth in (0.,.5,np.nan):
            z['depth'].fill(depth)
            self.assertEqual(assess(a,z,np.eye(4))['verdict'],'insufficient')
        t=np.eye(4);t[0,3]=10
        self.assertEqual(assess(a,a,t)['verdict'],'insufficient')

    def test_direction_and_intrinsics_respect_projected_coordinates(self):
        # A chromatic gradient on a plane and known 60 px offset: treating
        # the cameras as coincident produces a spurious contradiction.
        a=plane(); t=np.eye(4);t[0,3]=1.
        a['rgb'][:,:,:2]=95
        a['rgb'][:,:,2]=(37*np.exp(1.45*np.arange(192)/192)).astype(np.uint8)
        b=dict(a,rgb=np.roll(a['rgb'],60,axis=1))
        v=assess(a,b,t)
        rev=assess(b,a,np.linalg.inv(t))
        self.assertEqual(v['verdict'],'no_veto')
        self.assertEqual(assess(a,b,np.eye(4))['verdict'],'contradiction')
        self.assertEqual(rev['reverse'],v['forward'])
        self.assertGreater(v['forward']['rays'],100)

    def test_reports_global_white_balance_failure_mode(self):
        # This is not a general illuminant-invariant place recognizer.
        a=plane(); b=dict(a,rgb=a['rgb'].copy())
        b['rgb'][:,:,2]//=2
        self.assertEqual(assess(a,b,np.eye(4))['verdict'],'contradiction')

    def test_not_a_rigid_transform(self):
        a=plane(); t=np.eye(4);t[1,1]=-.1
        with self.assertRaises(ValueError):
            assess(a,a,t)
