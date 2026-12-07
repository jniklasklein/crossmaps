import sys
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from clip_crop_acceleration import mask_bounds, render_crop


class ExactClip(unittest.TestCase):
    def test_strided_crops_and_masks_byte_identical(self):
        rng=np.random.default_rng(140)
        rgb=rng.integers(0,256,(59,91,3),dtype=np.uint8)[::2,::2]
        for mask in (rng.random(rgb.shape[:2])>.63,np.ones(rgb.shape[:2],bool),np.zeros(rgb.shape[:2],bool)):
            for alpha in (0.,.17,.35,1.):
                bg=np.mean(rgb[mask],axis=0) if mask.any() else np.mean(rgb.reshape(-1,3),axis=0)
                for variant in ('context','masked','full'):
                    ref=rgb.copy()
                    if variant=='context':
                        ref[~mask]=np.clip(alpha*ref[~mask].astype(np.float32)+(1.-alpha)*np.asarray(bg,np.float32),0,255).astype(np.uint8)
                    if variant=='masked':ref[~mask]=np.asarray(bg,np.uint8)
                    np.testing.assert_array_equal(render_crop(rgb,mask,variant,alpha),ref)
            ys,xs=np.where(mask)
            self.assertEqual(mask_bounds(mask), (xs.min(),ys.min(),xs.max()+1,ys.max()+1) if len(xs) else None)

    def test_sparse_single_pixel_and_integer_mean(self):
        rgb=np.full((17,23,3),[7,170,59],dtype=np.uint8)
        m=np.zeros((17,23),bool);m[-1,-1]=True
        self.assertEqual(mask_bounds(m),(22,16,23,17))
        for alpha in (0.,.35,1.):
            np.testing.assert_array_equal(render_crop(rgb,m,'masked',alpha),rgb)


class ExactSam(unittest.TestCase):
    def test_bicubic_scores_stability_order_and_thresholds(self):
        try:
            import torch
            from simulation.gazebo.probes.esam_raster_trial import winning_rasters,stable_camera_rasters
        except ModuleNotFoundError as e:self.skipTest(str(e))
        from PIL import Image
        gen=torch.Generator().manual_seed(7)
        low=torch.randn(1,5,3,7,7,generator=gen)
        pred=torch.tensor([[[.3,.7,.7],[.55,.56,.58],[.9,.2,.3],[.2,.3,.97],[.5,.5,.5]]])
        target=(11,15)
        all_logits=torch.nn.functional.interpolate(low[0],target,mode='bicubic',align_corners=False)
        best=pred[0].argmax(dim=1); scores=pred[0][torch.arange(5),best].numpy()
        all_logits=all_logits[torch.arange(5),best].numpy()
        for floor in (0,.5,.6,1.):
            raw,sc=winning_rasters(low,pred,target,floor)
            np.testing.assert_array_equal(raw,all_logits[scores>=floor])
            np.testing.assert_array_equal(sc,scores[scores>=floor])
            for stab in (0.,.9,1.):
                masks,actual,sv=stable_camera_rasters(raw,sc,(37,58),.05,stab)
                inner=np.sum(all_logits>=.05,axis=(1,2)).astype(np.float32)
                outer=np.sum(all_logits>=-.05,axis=(1,2)).astype(np.float32)
                ratios=inner/np.maximum(outer,1.)
                take=(scores>=floor)&(ratios>=stab)
                np.testing.assert_array_equal(actual,scores[take])
                np.testing.assert_array_equal(sv,ratios[take])
                for got,logit in zip(masks,all_logits[take]):
                    ref=np.asarray(Image.fromarray((logit>=0).astype(np.uint8)*255).resize((58,37),Image.Resampling.NEAREST))>0
                    np.testing.assert_array_equal(got,ref)
