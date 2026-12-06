from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
import score_recorded_shared_ids  # register the application modules
from camera_id_agreement import CameraIdAudit
from collab_shared_projection import _freeze


class BilateralPixels(unittest.TestCase):
    def capture(self,a,r,seq,t,owners=None):
        fid=f'{r}_{seq}';rgb=np.zeros((32,32,3),np.uint8)
        rr=replace(_freeze(r,'session',seq*2_000_000_000,0.,rgb,
            np.ones((32,32),np.int32) if owners is None else owners),evidence_kind='capture_owners_v1')
        f=dict(robot_id=r,stamp_ns=rr.stamp_ns)
        truth=np.asarray(t) if not np.isscalar(t) else np.full((8,8),t,int)
        a.add(fid,f,rr,{'1':'a'*20},truth,{1:'crate',2:'pot'})

    def test_group_named_from_display_even_if_sparse_grader_never_named_it(self):
        a=CameraIdAudit(['crate','pot'],pair_ids=['A_1'])
        for r in ('A','B'):
            for i in range(1,5):self.capture(a,r,i,1)
        out=a.report(8);self.assertEqual(out['recovered'],dict(furnishing=1,wall=0,floor=0))
        self.assertEqual(out['recovered_names'],['crate'])
        self.assertEqual(out['raw_pair_votes']['A']['ids']['a'*20]['votes'],{'crate':64})
        self.assertNotIn('raw_pair_votes',a.report(8,compact=True))
        with self.assertRaisesRegex(ValueError,'Duplicate'):self.capture(a,'A',1,1)

    def test_confident_but_different_bilateral_names_are_wrong_not_shared(self):
        a=CameraIdAudit(['crate','pot'])
        for i in range(1,3):self.capture(a,'A',i,1);self.capture(a,'B',i,2)
        out=a.report(4);self.assertEqual(out['wrong_bilateral'],1)
        self.assertEqual(out['recovered_names'],[])

    def test_late_big_region_cannot_hide_early_inconsistent_views(self):
        a=CameraIdAudit(['crate','pot'])
        for i in range(1,9):
            self.capture(a,'A',i,2 if i in (1,2) else 1)
            self.capture(a,'B',i,1)
        out=a.report(16);self.assertEqual(out['pooled_only_names'],['crate'])
        self.assertEqual(out['recovered_names'],[])
        self.assertEqual(out['ambiguous_or_insufficient'],1)

    def test_void_or_one_pixel_not_a_named_object(self):
        a=CameraIdAudit(['crate'])
        for r in ('A','B'):
            for i in range(1,3):
                t=np.full((8,8),-1);t[0,0]=1
                self.capture(a,r,i,t)
        out=a.report(4)
        self.assertEqual(out['ambiguous_or_insufficient'],1)
        self.assertFalse(out['recovered_names'])
