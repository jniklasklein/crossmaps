import unittest
from unittest.mock import patch

import numpy as np

import replay_reconciled_parent_envelopes as recon
from collab_local_parents import _Region, _Shape


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.tracker=recon.Reconciler(); self.mask=np.zeros((20,30),bool);self.mask[3:12,4:15]=True
        pts=np.column_stack(np.where(self.mask)).astype(np.float32)/100
        pts=np.column_stack((pts,np.ones(len(pts),np.float32)))
        self.region=_Region(_Shape(np.median(pts,axis=0),pts,.14,None,.7),self.mask,{},int(self.mask.sum()))
        self.rp=patch.object(recon,'_extract',return_value=[self.region]);self.rp.start();self.addCleanup(self.rp.stop)
        self.ids=['native','bench'];self.blank='experiment:measured-envelope:3'

    def run_frame(self,stamp,position,raw,base,cal='test'):
        pose=np.eye(4);pose[0,3]=position
        f=dict(stamp_ns=int(1e9*stamp),calibration_id=cal,T_local_camera=pose,K=np.eye(3),
               rgb=np.zeros((*raw.shape,3),np.uint8),depth=np.ones_like(raw,np.float32))
        return self.tracker.observe(f,raw,self.ids,base,[*self.ids,self.blank],[],1)

    def test_requires_prior_native_measurements_at_different_poses(self):
        raw=self.mask.astype(np.int32);empty=np.zeros_like(raw);base=np.where(self.mask,3,empty)
        self.run_frame(1,0,raw,raw);self.run_frame(2,0,raw,raw)  # two stationary captures count once
        found,_,s=self.run_frame(3,.2,empty,base)
        self.assertEqual(s['abstain_components'],1);self.assertFalse(found.any())
        self.run_frame(4,.3,raw,raw)
        empty[4,5]=-2;base[4,5]=-2  # tentative is not an allowed repair site
        found,_,s=self.run_frame(5,.6,empty,base)
        self.assertEqual(s['reuse_components'],1);self.assertEqual(found[5,5],1);self.assertEqual(found[4,5],-2)
        self.assertFalse(found[~self.mask].any())
        # A conflicting camera calibration revokes all old anchor authority:
        # the guarded source's separately verified envelope stays a new ID.
        found,_,s=self.run_frame(6,.65,empty,base,cal='changed')
        self.assertEqual(s['new_components'],1);self.assertEqual(found[5,5],3)

    def test_rival_prior_and_mixed_current_id_each_veto(self):
        raw=self.mask.astype(np.int32);blank=np.zeros_like(raw);base=np.where(self.mask,3,blank)
        self.run_frame(1,0,raw,raw);self.run_frame(2,.2,raw,raw)
        mixed=blank.copy();mixed[15:17,5:14]=1
        inp=np.where(self.mask,3,mixed)
        out,_,stats=self.run_frame(3,.4,mixed,inp)
        np.testing.assert_array_equal(out,mixed);self.assertEqual(stats['abstain_components'],1)
        self.run_frame(4,.5,2*raw,2*raw)
        out,_,stats=self.run_frame(5,.7,blank,base)
        np.testing.assert_array_equal(out,blank);self.assertEqual(stats['abstain_components'],1)

    def test_cannot_overwrite_native_positive_or_tentative(self):
        native=self.mask.astype(np.int32);bad=np.where(self.mask,3,native)
        for raw in (native,-2*native):
            with self.assertRaisesRegex(ValueError,'preserve'):self.run_frame(1,0,raw,bad)


if __name__=='__main__':unittest.main()
